#! /usr/bin/env python3
# -*- coding: utf-8 -*-
from peewee import Model, SqliteDatabase, TextField, DateTimeField, BooleanField
import datetime
from main import DATABASE

db = SqliteDatabase(DATABASE)


class BaseModel(Model):
    """Base model class for all database models."""
    class Meta:
        database = db


class Message(BaseModel):
    """Model for storing chat messages.
    
    Attributes:
        role (str): Message role ('user' or 'assistant').
        content (str): Message text content.
        timestamp (datetime): When the message was created.
        has_image (bool): Whether message includes an image.
        image_path (str, optional): Path to image file if present.
    """
    role = TextField()  # 'user' or 'assistant'
    content = TextField()
    timestamp = DateTimeField(default=datetime.datetime.now)
    has_image = BooleanField(default=False)
    image_path = TextField(null=True)


class UserFact(BaseModel):
    """Model for storing facts about the user learned from conversations.
    
    Attributes:
        fact_text (str): The fact text.
        created_at (datetime): When the fact was created.
        tags (str, optional): Comma-separated tags for basic filtering.
    """
    fact_text = TextField()
    created_at = DateTimeField(default=datetime.datetime.now)
    tags = TextField(null=True)  # Comma separated tags for basic filtering


class LLMFact(BaseModel):
    """Model for storing facts about the LLM itself learned from conversations.
    
    Attributes:
        fact_text (str): The fact text.
        created_at (datetime): When the fact was created.
    """
    fact_text = TextField()
    created_at = DateTimeField(default=datetime.datetime.now)


def initialize_db():
    """Initialize database connection and create all tables if they don't exist."""
    db.connect()
    db.create_tables([Message, UserFact, LLMFact])
    db.close()

if __name__ == "__main__":
    initialize_db()
    print(f"Database {DB_NAME} initialized.")
