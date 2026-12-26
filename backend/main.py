
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from rag import retrieve_verses
from ollama import chat

from database import SessionLocal
from models import Conversation, Message


app = FastAPI(
    title="Theos API",
    description="AI-powered Bible assistant",
    version="1.0.0"
)


SYSTEM_PROMPT = """
You are Theos, a Christian Bible assistant.

Answer biblical questions from the Christian biblical
perspective. Be accurate, respectful, and clear.

Give direct answers and relevant Bible references.
Never invent Bible verses or references.
Admit when you are uncertain.
"""


# Request model
class ChatRequest(BaseModel):
    message: str
    conversation_id: int | None = None


# Response model
class ChatResponse(BaseModel):
    reply: str
    conversation_id: int


# Database session dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/")
def root():
    return {"message": "Welcome to Theos!"}


@app.post("/chat", response_model=ChatResponse)
def chat_with_ai(
    request: ChatRequest,
    db: Session = Depends(get_db)
):

    # 1. Find existing conversation or create a new one
    if request.conversation_id is not None:
        conversation = db.query(Conversation).filter(
            Conversation.id == request.conversation_id
        ).first()

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )
    else:
        conversation = Conversation()
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    # 2. Save the user's message
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content=request.message
    )

    db.add(user_message)
    db.commit()

    # 3. Retrieve conversation history
    history = db.query(Message).filter(
        Message.conversation_id == conversation.id
    ).order_by(Message.id).all()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for message in history:
        messages.append({
            "role": message.role,
            "content": message.content
        })

        # 4. Retrieve relevant Bible verses
    verses = retrieve_verses(request.message)

    bible_context = "\n".join(
        f'{verse["reference"]}: {verse["text"]}'
        for verse in verses
    )

    messages[0]["content"] += f"""

    Use these Bible passages when answering:
    {bible_context}

    Base biblical claims on these passages when relevant.
    Do not invent Bible references.
    """

    # 4. Send history to Qwen3
    response = chat(
        model="qwen3:8b",
        messages=messages
    )

    reply = response.message.content

    # 5. Save Theos's response
    assistant_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=reply
    )

    db.add(assistant_message)
    db.commit()

    return ChatResponse(
        reply=reply,
        conversation_id=conversation.id
    )
