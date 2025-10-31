from fastapi import FastAPI, Request, Form, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uuid
import os
import json
import datetime

# from utils import normalize_thread, build_thread_text

import re  # For regex pattern matching

# Load .env file if present so OPENAI_API_KEY set there is picked up automatically.
env_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_path):
    try:
        with open(env_path, 'r', encoding='utf-8') as _f:
            for _line in _f:
                l = _line.strip()
                if not l or l.startswith('#'):
                    continue
                if '=' not in l:
                    continue
                k, v = l.split('=', 1)
                k = k.strip()
                v = v.strip().strip('"\'')
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass

# Try to import OpenAI and transformers safely. We import both so we can attempt
# OpenAI first and fall back to the local HF pipeline on failure. We will only
# consider OpenAI usable if both the environment key and the `openai` package
# are present.
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    from transformers import pipeline
except Exception:
    pipeline = None

# Only enable OpenAI usage when we both have an API key and the OpenAI Client class
# successfully imported. Otherwise we'll prefer the HF pipeline as fallback.
USE_OPENAI = (OpenAI is not None) and bool(os.getenv('OPENAI_API_KEY'))


# app = FastAPI(title="CE Email Summarizer")

# In-memory stores (replace with DB in prod)
class Store:
    def __init__(self):
        self.data: Dict[str, Dict[str, Any]] = {}
    
    def clear(self):
        self.data.clear()
    
    def __getitem__(self, key):
        return self.data[key]
    
    def __setitem__(self, key, value):
        self.data[key] = value
    
    def __contains__(self, key):
        return key in self.data
    
    def values(self):
        return self.data.values()
    
    def items(self):
        return self.data.items()

THREAD_STORE = Store()
SUMMARY_STORE = Store()


# ---------- Models ----------
class EmailMessage(BaseModel):
    message_id: Optional[str]
    in_reply_to: Optional[str] = None
    subject: str
    from_addr: str
    to_addrs: List[str]
    date: str # ISO string
    body: str


class ThreadIn(BaseModel):
    thread_id: Optional[str]
    messages: List[EmailMessage]


class ApprovePayload(BaseModel):
    summary_id: str
    approved: bool
    editor_notes: Optional[str] = None
    final_text: Optional[str] = None


#--------------------------------------------------------------------------------------
def normalize_thread(thread: ThreadIn):
    """
    Normalize a raw ThreadIn object:
    - Sort messages by date.
    - Clean whitespace/newlines.
    - Prepare a simple dict representation.
    """
    messages = sorted(thread.messages, key=lambda m: m.date)

    cleaned_msgs = []
    for msg in messages:
        cleaned_body = " ".join(msg.body.strip().split())  # remove excessive spaces/newlines
        cleaned_msgs.append({
            "id": msg.message_id,
            "from": msg.from_addr,
            "to": msg.to_addrs,
            "date": msg.date,
            "body": cleaned_body,
            "subject": msg.subject
        })

    normalized = {
        "thread_id": thread.thread_id,
        "messages": cleaned_msgs,
        "message_count": len(cleaned_msgs)
    }

    return normalized


def build_thread_text(normalized_thread: dict) -> str:
    """
    Build a concatenated text blob from normalized email messages.
    Used as input to summarization models.
    Formats the thread in a clean, conversation-style format.
    """
    lines = []
    
    last_subject = None
    for msg in normalized_thread["messages"]:
        sender = msg["from"]
        date = msg["date"]
        body = msg["body"]
        subject = msg["subject"]
        
        # Add subject only for the first message or if it changes and doesn't contain Re: or Fwd:
        if subject and subject != last_subject and not any(prefix in subject.lower() for prefix in ['re:', 'fwd:']):
            lines.append(f"Subject: {subject}\n")
            last_subject = subject
        
        # Format the message in a cleaner way, removing technical details
        lines.append(f"{sender} wrote:")
        # Clean up any remaining thread IDs, order IDs from the message body
        clean_body = re.sub(r'(Thread ID:|Order ID:|Email Thread Start:|Email Thread End:).*?\n', '', body, flags=re.IGNORECASE)
        lines.append(clean_body.strip())
        lines.append("")  # Empty line between messages
    
    return "\n".join(lines)


# ---------- Workflow Management ----------
def export_approved_summaries(format: str = 'json') -> str:
    """
    Export approved summaries in a format useful for associates.
    Formats: 'json', 'csv', 'text'
    Returns: Formatted string containing approved summaries
    """
    def escape_csv(text):
        if not isinstance(text, str):
            text = str(text)
        return f'"{text.replace(chr(34), chr(34)+chr(34))}"'
    
    approved = [s for s in SUMMARY_STORE.values() if s.get('approved', False)]
    
    if format == 'json':
        export_data = []
        for summary in approved:
            structured = summary.get('structured', {})
            export_data.append({
                'thread_id': summary['thread_id'],
                'summary_date': summary['created_at'],
                'order_id': structured.get('order_id', 'N/A'),
                'product': structured.get('product', 'N/A'),
                'executive_summary': structured.get('executive_summary', ''),
                'decisions': structured.get('decisions', []),
                'action_items': structured.get('action_items', []),
                'editor_notes': summary.get('editor_notes', '')
            })
        return json.dumps(export_data, indent=2)
    
    elif format == 'csv':
        lines = ['thread_id,summary_date,order_id,product,executive_summary,decisions,action_items,editor_notes']
        for summary in approved:
            structured = summary.get('structured', {})
            decisions = '; '.join(structured.get('decisions', []))
            actions = '; '.join(structured.get('action_items', []))
            
            row = [
                summary['thread_id'],
                summary['created_at'],
                structured.get('order_id', 'N/A'),
                structured.get('product', 'N/A'),
                structured.get('executive_summary', ''),
                decisions,
                actions,
                summary.get('editor_notes', '')
            ]
            lines.append(','.join(escape_csv(field) for field in row))
        return '\n'.join(lines)
    
    else:  # text format
        parts = []
        separator = '=' * 50
        
        for summary in approved:
            structured = summary.get('structured', {})
            section = []
            
            # Basic information
            section.extend([
                f"Thread ID: {summary['thread_id']}",
                f"Date: {summary['created_at']}",
                f"Order ID: {structured.get('order_id', 'N/A')}",
                f"Product: {structured.get('product', 'N/A')}",
                "",
                "Executive Summary:",
                structured.get('executive_summary', ''),
                "",
                "Decisions:"
            ])
            
            # Add decisions
            decisions = structured.get('decisions', [])
            if decisions:
                section.extend(f"- {d}" for d in decisions)
            else:
                section.append("(No decisions recorded)")
            
            # Add action items
            section.extend(["", "Action Items:"])
            actions = structured.get('action_items', [])
            if actions:
                section.extend(f"- {a}" for a in actions)
            else:
                section.append("(No action items recorded)")
            
            # Add notes and separator
            section.extend([
                "",
                "Editor Notes:",
                summary.get('editor_notes', '(No notes provided)'),
                "",
                separator,
                ""
            ])
            
            parts.append('\n'.join(section))
        
        return '\n'.join(parts)


def approve_summary(summary_id: str, approved: bool, declined: bool = False, editor_notes: Optional[str] = None, final_text: Optional[str] = None) -> Dict[str, Any]:
    """
    Update the approval status of a summary and optionally add editor notes or modified text.
    Returns the updated summary record.
    """
    if summary_id not in SUMMARY_STORE:
        raise ValueError(f"Summary with ID {summary_id} not found")
    
    summary = SUMMARY_STORE[summary_id]
    summary['approved'] = approved
    summary['declined'] = declined
    if editor_notes is not None:
        summary['editor_notes'] = editor_notes
    if final_text is not None:
        summary['final_text'] = final_text
    
    SUMMARY_STORE[summary_id] = summary
    return summary

def get_summary(summary_id: str) -> Dict[str, Any]:
    """
    Retrieve a summary by its ID.
    """
    if summary_id not in SUMMARY_STORE:
        raise ValueError(f"Summary with ID {summary_id} not found")
    return SUMMARY_STORE[summary_id]

def get_thread_summaries(thread_id: str) -> List[Dict[str, Any]]:
    """
    Get all summaries for a specific thread.
    """
    return [s for s in SUMMARY_STORE.values() if s['thread_id'] == thread_id]

# ---------- Summarizer abstraction ----------
class Summarizer:
    def __init__(self):
        self.mode = 'openai' if USE_OPENAI else 'local'
        # Initialize OpenAI client if available
        self.client = None
        self._processed_threads = set()  # Track processed thread IDs
        if USE_OPENAI and OpenAI is not None:
            try:
                self.client = OpenAI()  # reads from OPENAI_API_KEY env var
            except Exception as e:
                print(f'Warning: Could not initialize OpenAI client: {e}')

        # Always initialize HuggingFace pipeline as fallback
        self.pipe = None
        if pipeline is not None:
            try:
                # Use a model specifically trained for email summarization
                self.pipe = pipeline(
                    'summarization',
                    model='wordcab/t5-small-email-summarizer',
                    truncation=True,
                    max_length=150,
                    min_length=30,  # email summaries can be shorter
                    do_sample=False,  # use greedy decoding for more coherent output
                    clean_up_tokenization_spaces=True
                )
            except Exception as e:
                print(f'Warning: Could not initialize HuggingFace pipeline: {e}')
                self.pipe = pipeline('summarization', model='facebook/bart-large-cnn', truncation=True)


    def summarize_text(self, text: str, thread_id: str, max_length=150) -> Dict[str, Any]:
        """Summarize the given text. Can be called multiple times for the same thread."""
            
        # Preferred behavior: use OpenAI if configured and available; otherwise use HF pipeline.
        # No other fallbacks are allowed per user request — if neither is available, raise an error.
        # 1) Try OpenAI when USE_OPENAI is True and the `openai` package is present.
        if USE_OPENAI and self.client is not None:
            prompt = (
                "You are a customer service analyst summarizing email conversations. Focus on the business context "
                "and customer interaction details only.\n\n"
                "CRITICAL REQUIREMENTS:\n"
                "1. ORDER DETAILS:\n"
                "   - Extract customer order numbers (e.g., 'Order #1234', 'Reference: ABC-123')\n"
                "   - Do NOT include internal thread IDs or technical references\n\n"
                "2. PRODUCT INFORMATION:\n"
                "   - Identify actual products or services being discussed\n"
                "   - Include model numbers or specifications if relevant\n"
                "   - Exclude technical metadata or system identifiers\n\n"
                "3. SUMMARY GUIDELINES:\n"
                "   - Focus on customer-facing information only\n"
                "   - Summarize the actual business discussion\n"
                "   - Exclude system metadata, thread IDs, or technical markers\n"
                "   - Keep timeline focused on business events, not message timestamps\n\n"
                "Provide a JSON response with this structure:\n"
                "{\n"
                '  "order_id": "CUSTOMER_ORDER_NUMBER_OR_NULL",\n'
                '  "product": "ACTUAL_PRODUCT_DETAILS_OR_NULL",\n'
                '  "executive_summary": "2-3 sentence business-focused overview",\n'
                '  "decisions": ["business decisions made"],\n'
                '  "action_items": ["required actions with owners"],\n'
                '  "unanswered_questions": ["open business questions"],\n'
                '  "timeline": ["key business events and resolutions"]\n'
                "}\n\n"
                "NOTE: Focus ONLY on actual business content. Ignore any technical markers, thread IDs, or system metadata.\n\n"
                f"Email conversation:\n" + text
            )
            try:
                # Use the client object to make API calls (new SDK pattern)
                resp = self.client.chat.completions.create(
                    model='gpt-3.5-turbo',  # or 'gpt-4' if you have access
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=800,
                )
            except Exception as e:
                # OpenAI failed. If HF pipeline is available, fall back to it. Otherwise raise.
                if getattr(self, 'pipe', None) is not None:
                    try:
                        # Get base summary from HuggingFace
                        res = self.pipe(text, max_length=max_length, min_length=50, do_sample=False)
                        if isinstance(res, (list, tuple)) and len(res) > 0 and isinstance(res[0], dict):
                            summary = res[0].get('summary_text') or res[0].get('generated_text') or str(res[0])
                            
                            # Convert HF plain summary into structured format
                            # Try to extract order ID and product from the summary
                            summary_text = summary.strip()
                            
                            # Look for order ID patterns (excluding thread IDs)
                            order_id = None
                            order_patterns = [
                                r'order\s*#?\s*(\d{4,}(?:[-\w]*\d)?)',  # Match longer numbers likely to be orders
                                r'order\s*id\s*[:=]?\s*([A-Z0-9]{4,}(?:[-]\d+)?)',  # Alpha-numeric order IDs
                                r'reference\s*#?\s*([A-Z0-9]{4,}(?:[-]\d+)?)',  # Reference numbers
                                r'purchase\s*#?\s*(\d{4,}(?:[-\w]*\d)?)'  # Purchase numbers
                            ]
                            
                            # Skip any matches that look like thread IDs or technical identifiers
                            exclude_patterns = [
                                r'thread[-_]?id',
                                r'message[-_]?id',
                                r'internal[-_]?ref'
                            ]
                            
                            for pattern in order_patterns:
                                match = re.search(pattern, text, re.IGNORECASE)
                                if match:
                                    potential_id = match.group(1)
                                    # Check if it's not a technical ID
                                    if not any(re.search(exclude, potential_id, re.IGNORECASE) 
                                             for exclude in exclude_patterns):
                                        order_id = potential_id
                                        break
                            
                            # Extract product information (focus on actual products)
                            product = None
                            product_patterns = [
                                r'purchasing\s+(?:a\s+)?([^.,\n]+?(?:model|unit|system|device)[^.,\n]+)',
                                r'ordered\s+(?:a\s+)?([^.,\n]+?(?:model|unit|system|device)[^.,\n]+)',
                                r'regarding\s+(?:the\s+)?([^.,\n]+?(?:model|unit|system|device)[^.,\n]+)',
                                r'product:\s*([^.,\n]+)',
                                r'item:\s*([^.,\n]+)'
                            ]
                            
                            for pattern in product_patterns:
                                match = re.search(pattern, text, re.IGNORECASE)
                                if match:
                                    product_text = match.group(1).strip()
                                    # Clean up the product text
                                    product_text = re.sub(r'\b(thread|id|reference)\b', '', product_text, flags=re.IGNORECASE)
                                    product = product_text.strip()
                            
                            structured_summary = {
                                "order_id": order_id,
                                "product": product,
                                "executive_summary": summary_text,
                                "decisions": [],  # HF model doesn't extract these specifically
                                "action_items": [],
                                "unanswered_questions": [],
                                "timeline": ["Summary generated using local summarization model"]
                            }

                            # Create a summary record with approval workflow status
                            summary_id = str(uuid.uuid4())
                            summary_record = {
                                "summary_id": summary_id,
                                "thread_id": thread_id,
                                "created_at": datetime.datetime.now().isoformat(),
                                "structured": structured_summary,
                                "approved": False,  # Requires explicit approval
                                "editor_notes": None,
                                "final_text": json.dumps(structured_summary, indent=2)
                            }

                            # Store the summary for later approval
                            SUMMARY_STORE[summary_id] = summary_record
                            return summary_record

                        raise RuntimeError('HF pipeline returned unexpected result structure')
                    except Exception as e2:
                        raise RuntimeError(f'OpenAI call failed: {e}; HF pipeline fallback also failed: {e2}')
                else:
                    raise RuntimeError(f'OpenAI call failed: {e}; HF pipeline not available as fallback')

            # Extract OpenAI response text from the new SDK response object
            if resp and hasattr(resp, 'choices') and len(resp.choices) > 0:
                first = resp.choices[0]
                if hasattr(first, 'message') and hasattr(first.message, 'content'):
                    try:
                        # Parse the JSON response from OpenAI
                        structured_summary = json.loads(first.message.content)
                    except json.JSONDecodeError:
                        # If response is not valid JSON, create a basic structure
                        structured_summary = {
                            "executive_summary": first.message.content,
                            "decisions": [],
                            "action_items": [],
                            "unanswered_questions": [],
                            "timeline": []
                        }

                    # Create a summary record with approval workflow status
                    summary_id = str(uuid.uuid4())
                    summary_record = {
                        "summary_id": summary_id,
                        "thread_id": thread_id,
                        "created_at": datetime.datetime.now().isoformat(),
                        "structured": structured_summary,
                        "approved": False,  # Requires explicit approval
                        "editor_notes": None,
                        "final_text": json.dumps(structured_summary, indent=2)
                    }

                    # Store the summary for later approval
                    SUMMARY_STORE[summary_id] = summary_record
                    return summary_record

                # Fallback to string representation if structure unexpected
                return str(first)
            else:
                # No usable OpenAI response; try HF if available
                if getattr(self, 'pipe', None) is not None:
                    try:
                        res = self.pipe(text, max_length=max_length, min_length=40, do_sample=False)
                        if isinstance(res, (list, tuple)) and len(res) > 0 and isinstance(res[0], dict):
                            return res[0].get('summary_text') or res[0].get('generated_text') or str(res[0])
                        raise RuntimeError('HF pipeline returned unexpected result structure')
                    except Exception as e2:
                        raise RuntimeError(f'OpenAI returned no usable content; HF pipeline fallback failed: {e2}')
                raise RuntimeError('OpenAI returned no usable content and HF pipeline not available')

        # 2) OpenAI not configured/available — use HF pipeline if available
        if getattr(self, 'pipe', None) is not None:
            try:
                res = self.pipe(text, max_length=max_length, min_length=40, do_sample=False)
                if isinstance(res, (list, tuple)) and len(res) > 0 and isinstance(res[0], dict):
                    return res[0].get('summary_text') or res[0].get('generated_text') or str(res[0])
                raise RuntimeError('HF pipeline returned unexpected result structure')
            except Exception as e:
                raise RuntimeError(f'HF pipeline failed: {e}')

        # Neither OpenAI nor HF pipeline available
        raise RuntimeError('No summarization backend available: install `transformers` (and a backend like torch) or configure OpenAI (OPENAI_API_KEY and openai package).')


if __name__ == '__main__':
    print("This module should be imported, not run directly.")

