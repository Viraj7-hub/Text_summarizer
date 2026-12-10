from pathlib import Path
import re
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_summary_model"

app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using T5",
    version="1.0",
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR))

model = T5ForConditionalGeneration.from_pretrained(str(MODEL_DIR))
tokenizer = T5Tokenizer.from_pretrained(str(MODEL_DIR))

# Select best available compute device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)
model.eval()
model_lock = threading.Lock()


class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text: str) -> str:
    """Strip HTML tags and normalize whitespace while preserving original casing."""
    # Remove any HTML tags from raw input text
    text = re.sub(r"<.*?>", " ", text)
    # Replace newlines and carriage returns with single spaces
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse multiple consecutive spaces into one
    text = re.sub(r"\s+", " ", text)
    # Keep original casing so T5's cased SentencePiece tokenizer retains proper nouns
    return text.strip()


def postprocess_summary(text: str) -> str:
    """Clean stray leading punctuation and restore sentence capitalization."""
    # Strip leading periods, commas, or whitespace emitted by the decoder
    text = re.sub(r"^[\s.,;:!?-]+", "", text).strip()
    if not text:
        return text

    # Capitalize the first letter of each non-empty sentence for clean UI rendering
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    capitalized = [s[0].upper() + s[1:] for s in sentences]
    return " ".join(capitalized)


def summarize_dialogue(dialogue: str) -> str:
    """Generate a deduplicated, clean summary using the loaded T5 model."""
    # Clean whitespace and HTML without lowercasing
    cleaned = clean_data(dialogue)

    # Omit padding='max_length' for single-item inference to avoid computing pad tokens
    inputs = tokenizer(
        cleaned,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with model_lock, torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            # Allow short inputs to stop naturally without forcing extra filler tokens
            min_length=5,
            max_length=120,
            num_beams=4,
            # Block any 3-word phrase from repeating in the generated summary
            no_repeat_ngram_size=3,
            # Penalize tokens that have already appeared in the sequence
            repetition_penalty=1.2,
            # Slightly favor concise, complete thoughts (< 1.0 = shorter, > 1.0 = longer)
            length_penalty=0.9,
            early_stopping=True,
        )

    # Decode token IDs back to string and strip special tokens (<pad>, </s>)
    raw_summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    # Fix leading punctuation and sentence casing before returning to FastAPI
    return postprocess_summary(raw_summary)


# API endpoints
@app.post("/summarize/")
def summarize(dialogue_input: DialogueInput):
    if not dialogue_input.dialogue.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")