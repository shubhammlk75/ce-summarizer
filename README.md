# CE-Summarizer: Email Thread Summarization Tool

A FastAPI-based web application that summarizes customer service email threads using AI models (OpenAI GPT or HuggingFace transformers). The tool provides a user-friendly interface for reviewing, approving, and exporting summaries.

## Features

- **AI-Powered Summarization**
  - Primary: OpenAI GPT models (when API key is configured)
  - Fallback: HuggingFace transformers (wordcab/t5-small-email-summarizer)
  - Structured summaries with executive overview, decisions, and action items

- **Web Interface**
  - Clean, responsive UI for reviewing summaries
  - Real-time approval/rejection workflow
  - Status tracking (pending/approved/declined)
  - Filter views for pending items

- **Export Capabilities**
  - Multiple format support: JSON, CSV, Text
  - Customized formatting for each export type
  - Downloads with appropriate content types

- **Thread Processing**
  - Handles complex email threads
  - Maintains conversation context
  - Extracts order IDs and product information
  - Normalizes message format

## Requirements

- Python 3.10 - 3.11
- Key dependencies:
  ```
  fastapi>=0.120.2
  jinja2>=3.1.6
  openai>=2.6.1 (optional)
  transformers>=4.57.1
  torch>=2.9.0
  uvicorn>=0.38.0
  ```

## Setup

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd ce-summarizer
   ```

2. **Set Up Python Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure OpenAI (Optional)**
   - Create a `.env` file in the project root
   - Add your OpenAI API key:
     ```
     OPENAI_API_KEY=your-api-key-here
     ```

4. **Start the Server**
   ```bash
   uvicorn main:app --reload
   ```
   Or use VS Code's launch configuration (already included in `.vscode/launch.json`).

## Usage

1. **Access the Web Interface**
   - Open `http://localhost:8000` in your browser
   - View the dashboard with summary statistics

2. **Upload Email Threads**
   - Use the upload form to submit JSON files containing email threads
   - Format should match the sample structure in `ce_exercise_threads_UPDATED.txt`

3. **Review Summaries**
   - Each summary shows:
     - Order and product details
     - Executive summary
     - Key decisions
     - Action items
   - Use approve/decline buttons to process summaries

4. **Export Approved Summaries**
   - Click export buttons in the header
   - Choose from JSON, CSV, or Text formats
   - Downloads include all approved summaries

## API Endpoints

- `GET /` - Main web interface
- `POST /upload` - Upload and process email threads
- `GET /api/export` - Export approved summaries
- `POST /api/summaries/{summary_id}/approve` - Approve/decline summaries
- `GET /api/summaries/{summary_id}` - Get specific summary
- `GET /api/threads/{thread_id}/summaries` - Get all summaries for a thread

## Development

Built using:
- FastAPI for the backend API
- Jinja2 for HTML templating
- OpenAI/HuggingFace for AI summarization
- Custom CSS for styling
- Vanilla JavaScript for interactivity

## License

This project is prototype and can be used in production with small enhancements. 

