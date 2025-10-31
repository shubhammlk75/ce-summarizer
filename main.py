from fastapi import FastAPI, Request, Form, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uuid
import os
import json
import datetime

# Check for OpenAI availability
USE_OPENAI = bool(os.getenv('OPENAI_API_KEY'))
if USE_OPENAI:
    import openai
else:
    try:
        from transformers import pipeline
    except Exception:
        pipeline = None

# Import all needed utilities from utils.py
from utils import (
    normalize_thread, build_thread_text, Summarizer, 
    approve_summary, get_summary, get_thread_summaries, 
    THREAD_STORE, SUMMARY_STORE, export_approved_summaries
)

# Dictionary to map thread IDs to summary IDs
thread_summary_map = {}

app = FastAPI(title="CE Email Summarizer")

# Set up Jinja2 templates and static files
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize the summarizer
summarizer = Summarizer()

def reset_summarizer():
    """Reset the summarizer's processed threads tracking"""
    summarizer._processed_threads.clear()

def is_thread_processed(thread_id: str) -> bool:
    """Check if a thread has already been processed"""
    return any(summary['thread_id'] == thread_id for summary in SUMMARY_STORE.values())


@app.get("/api/export")
async def export_summaries(format: str = 'json'):
    """Export approved summaries in the specified format"""
    try:
        content = export_approved_summaries(format)
        
        content_type = {
            'json': 'application/json',
            'csv': 'text/csv',
            'text': 'text/plain'
        }.get(format, 'text/plain')
        
        filename = f"approved_summaries.{format}"
        
        response = Response(content=content)
        response.headers["Content-Disposition"] = f"attachment; filename={filename}"
        response.headers["Content-Type"] = content_type
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def get_summary_counts():
    """Calculate the counts of summaries by status"""
    approved = 0
    declined = 0
    pending = 0
    
    for summary in SUMMARY_STORE.values():
        if summary.get('approved'):
            approved += 1
        elif summary.get('declined'):
            declined += 1
        else:
            pending += 1
            
    return {
        'approved_count': approved,
        'declined_count': declined,
        'pending_count': pending
    }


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
    declined: Optional[bool] = False
    editor_notes: Optional[str] = None
    final_text: Optional[str] = None

# ---------- Approval Workflow Endpoints ----------
@app.post("/api/summaries/{summary_id}/approve")
async def approve_summary_endpoint(summary_id: str, payload: ApprovePayload):
    """
    Approve or reject a summary. Optionally provide editor notes and final text.
    """
    try:
        updated = approve_summary(
            summary_id=summary_id,  # Use the path parameter
            approved=payload.approved,
            declined=not payload.approved,  # Set declined opposite to approved
            editor_notes=payload.editor_notes,
            final_text=payload.final_text
        )
        
        # Re-calculate counts after update
        counts = get_summary_counts()
        updated['counts'] = counts
        
        return JSONResponse(status_code=200, content=updated)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/summaries/{summary_id}")
async def get_summary_endpoint(summary_id: str):
    """
    Get a specific summary by ID.
    """
    try:
        return get_summary(summary_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/threads/{thread_id}/summaries")
async def get_thread_summaries_endpoint(thread_id: str):
    """
    Get all summaries for a specific thread.
    """
    return get_thread_summaries(thread_id)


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


# ---------- Summarizer abstraction ----------
class Summarizer:
    def __init__(self):
        self.mode = 'openai' if USE_OPENAI else 'local'
        if not USE_OPENAI:
            if pipeline is None:
                raise RuntimeError('Transformers pipeline not available. Install `transformers` or set OPENAI_API_KEY.')
            # use a summarization model good for short/medium content
            self.pipe = pipeline('summarization', model='facebook/bart-large-cnn', truncation=True)


    def summarize_text(self, text: str, max_length=150) -> str:
        if USE_OPENAI:
            # Use OpenAI ChatCompletion for summarization style prompts
            prompt = (
            "You are a business email thread summarizer. Focus on extracting key business information while ignoring technical details like thread IDs and email headers. "
            "Structure your response as JSON with these sections:\n"
            "- executive_summary: Brief overview of the main business discussion\n"
            "- decisions: Key decisions made (as bullet points)\n"
            "- action_items: Required follow-up actions (as bullet points)\n"
            "- unanswered_questions: Open questions needing resolution\n"
            "Avoid including:\n"
            "- Thread IDs, order IDs, or other technical identifiers\n"
            "- Email headers or thread markers\n"
            "- System-generated text\n\n"
            f"Email thread content:\n" + text
            )
            resp = openai.ChatCompletion.create(
            model='gpt-4o-mini',
            messages=[{"role":"user","content":prompt}],
            temperature=0.2,
            max_tokens=800,
            )
            return resp['choices'][0]['message']['content']
        else:
            # Local pipeline: produce a short abstractive summary, then we will post-process
            res = self.pipe(text, max_length=max_length, min_length=40, do_sample=False)
            return res[0]['summary_text']

# ----------------- Web Interface Endpoints -----------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request, show_pending_only: bool = False):
    """
    Render the main page with summaries.
    """
    # Get unique summaries using thread_summary_map
    unique_summaries = []
    processed_thread_ids = set()
    
    for summary in SUMMARY_STORE.values():
        thread_id = summary.get('thread_id')
        if thread_id in processed_thread_ids:
            continue
            
        processed_thread_ids.add(thread_id)
        # Ensure boolean fields
        summary['approved'] = bool(summary.get('approved', False))
        summary['declined'] = bool(summary.get('declined', False))
        unique_summaries.append(summary)
    
    # Filter based on status if needed
    if show_pending_only:
        unique_summaries = [s for s in unique_summaries if not s['approved'] and not s['declined']]
    
    # Sort summaries by date (newest first)
    unique_summaries.sort(key=lambda x: x.get('created_at', ''), reverse=True)
    
    # Calculate counts from unique summaries
    approved = sum(1 for s in unique_summaries if s['approved'])
    declined = sum(1 for s in unique_summaries if s['declined'])
    pending = sum(1 for s in unique_summaries if not s['approved'] and not s['declined'])
    
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "summaries": unique_summaries,
            "show_pending_only": show_pending_only,
            "pending_count": pending,
            "approved_count": approved,
            "declined_count": declined
        }
    )

def clear_stores():
    """Clear both thread and summary stores and reset the summarizer"""
    THREAD_STORE.clear()
    SUMMARY_STORE.clear()
    reset_summarizer()

def log_store_state():
    """Log the current state of thread and summary stores"""
    print("\n=== Current Store State ===")
    print(f"Thread Store size: {len(THREAD_STORE.data)}")
    print(f"Summary Store size: {len(SUMMARY_STORE.data)}")
    print("Thread IDs in Thread Store:", list(THREAD_STORE.data.keys()))
    print("Summary IDs and their Thread IDs:")
    for sid, summary in SUMMARY_STORE.data.items():
        print(f"Summary ID: {sid} -> Thread ID: {summary['thread_id']}")
    print("=========================\n")

@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    """
    Handle file upload containing email threads.
    """
    try:
        # Clear all data structures
        THREAD_STORE.clear()
        SUMMARY_STORE.clear()
        thread_summary_map.clear()
        
        content = await file.read()
        data = json.loads(content)
        threads = data.get('threads', [data])
        print(f"Processing {len(threads)} threads from uploaded file")
        
        summary_ids = []
        for thread_data in threads:
            thread_id = thread_data.get('thread_id')
            if not thread_id:
                print("Skipping thread with no ID")
                continue
                
            print(f"Processing thread {thread_id}")
            messages = []
            for msg in thread_data.get('messages', []):
                messages.append(EmailMessage(
                    message_id=msg.get('id'),
                    subject=thread_data.get('subject', ''),
                    from_addr=msg.get('sender', ''),
                    to_addrs=[msg.get('recipient', 'customer')],
                    date=msg.get('timestamp', ''),
                    body=msg.get('body', '')
                ))
            
            thread_obj = ThreadIn(thread_id=thread_id, messages=messages)
            normalized = normalize_thread(thread_obj)
            THREAD_STORE[thread_id] = normalized
            
            # Generate summary
            text_blob = build_thread_text(normalized)
            try:
                summary = summarizer.summarize_text(text_blob, thread_id=thread_id)
                if not summary:
                    print(f"Warning: Empty summary generated for thread {thread_id}")
                    continue
                    
                # Create new summary record
                summary_id = str(uuid.uuid4())
                summary_ids.append(summary_id)
                thread_summary_map[thread_id] = summary_id
                
                # Store the summary with structured data
                summary_data = {
                    'summary_id': summary_id,
                    'thread_id': thread_id,
                    'created_at': datetime.datetime.now().isoformat(),
                    'structured': summary.get('structured', {}) if isinstance(summary, dict) else {'executive_summary': summary},
                    'approved': False,
                    'declined': False,
                    'editor_notes': None,
                    'final_text': None
                }
                
                # Ensure we have at least an executive summary
                if not summary_data['structured'].get('executive_summary'):
                    if isinstance(summary, str):
                        summary_data['structured']['executive_summary'] = summary
                    elif isinstance(summary, dict):
                        summary_data['structured']['executive_summary'] = str(summary)
                
                SUMMARY_STORE[summary_id] = summary_data
                print(f"Created summary {summary_id} for thread {thread_id}")
                
            except Exception as e:
                print(f"Error processing thread {thread_id}: {str(e)}")
                continue
                
        # Get updated counts
        counts = get_summary_counts()
        
        # Get processed summaries
        processed_summaries = [SUMMARY_STORE[sid] for sid in summary_ids]
        
        # Return the processed summaries and updated counts
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "summaries": processed_summaries,
                "show_pending_only": True,
                "message": f"Successfully processed {len(processed_summaries)} threads",
                "pending_count": counts["pending_count"],
                "approved_count": counts["approved_count"],
                "declined_count": counts["declined_count"]
            }
        )
        
        summary_ids = []  # Track newly created summaries
        for thread_data in data.get('threads', [data]):  # Handle both array and single thread
            messages = []
            for msg in thread_data.get('messages', []):
                messages.append(EmailMessage(
                    message_id=msg.get('id'),
                    subject=thread_data.get('subject', ''),
                    from_addr=msg.get('sender', ''),
                    to_addrs=[msg.get('recipient', 'customer')],
                    date=msg.get('timestamp', ''),
                    body=msg.get('body', '')
                ))
            
            # Get thread ID from the data
            thread_id = thread_data.get('thread_id')
            if not thread_id:
                thread_id = str(uuid.uuid4())
            
            print(f"\nProcessing thread with ID: {thread_id}")
            
            # Skip if this thread has already been processed
            if is_thread_processed(thread_id):
                print(f"Skipping thread {thread_id} - already processed")
                continue
                
            thread = ThreadIn(
                thread_id=thread_id or str(uuid.uuid4()),
                messages=messages
            )
            
            # Process the thread
            normalized = normalize_thread(thread)
            THREAD_STORE[normalized['thread_id']] = normalized
            text_blob = build_thread_text(normalized)
            print(f"Normalized thread {normalized['thread_id']} with {len(messages)} messages")
            
            # Generate summary
            summary = summarizer.summarize_text(text_blob, thread_id=normalized['thread_id'])
            print("Generated summary")
            
            # Store summary
            summary_id = str(uuid.uuid4())
            summary_ids.append(summary_id)
            summary_data = {
                'summary_id': summary_id,
                'thread_id': normalized['thread_id'],
                'created_at': datetime.datetime.now().isoformat(),
                'structured': summary.get('structured', {}),
                'approved': False,
                'declined': False,
                'editor_notes': None,
                'final_text': None
            }
            
            SUMMARY_STORE[summary_id] = summary_data
            print(f"Stored summary with ID: {summary_id}")
            log_store_state()
        
        # Show only the newly uploaded summaries for review
        summaries = [SUMMARY_STORE[sid] for sid in summary_ids]
        # Get updated counts
        counts = get_summary_counts()
        
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "summaries": summaries,
                "show_pending_only": True,
                "message": "File processed successfully. Please review the following summaries.",
                "pending_count": counts["pending_count"],
                "approved_count": counts["approved_count"],
                "declined_count": counts["declined_count"]
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint removed - duplicate handler

