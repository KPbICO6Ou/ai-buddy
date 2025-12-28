#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest
from unittest.mock import patch, MagicMock
import os
from peewee import SqliteDatabase
from database import initialize_db, UserFact, LLMFact, Message, db
from ollama import OllamaClient

class TestAIBuddy(unittest.TestCase):
    """Test suite for AI Buddy application."""
    
    def setUp(self):
        """Set up test environment with in-memory database."""
        # Use an in-memory DB for testing
        self.test_db = SqliteDatabase(':memory:')
        self.test_db.bind([UserFact, LLMFact, Message], bind_refs=False, bind_backrefs=False)
        self.test_db.connect()
        self.test_db.create_tables([UserFact, LLMFact, Message])
        self.client = OllamaClient()

    def tearDown(self):
        """Clean up test environment after each test."""
        self.test_db.drop_tables([UserFact, LLMFact, Message])
        self.test_db.close()

    def test_memory_extraction(self):
        """Test extraction of memory tags from LLM response."""
        response_text = """
Hello! It's great to meet you.

[MEMORY:USER]
User likes pizza
[END_MEMORY]

[MEMORY:SELF]
I am an AI
[END_MEMORY]
"""
        clean_text = self.client.extract_memories(response_text)
        
        self.assertIn("Hello!", clean_text)
        self.assertNotIn("[MEMORY:USER]", clean_text)
        
        user_facts = list(UserFact.select())
        self.assertEqual(len(user_facts), 1)
        self.assertEqual(user_facts[0].fact_text, "User likes pizza")
        
        llm_facts = list(LLMFact.select())
        self.assertEqual(len(llm_facts), 1)
        self.assertEqual(llm_facts[0].fact_text, "I am an AI")

    @patch('requests.post')
    def test_chat_flow(self, mock_post):
        """Test complete chat flow including message saving and memory extraction."""
        # Mock Ollama response
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "response": "I heard you!\n[MEMORY:USER]\nUser said hello\n[END_MEMORY]"
        }
        mock_post.return_value = mock_response

        response = self.client.chat("Hello there")
        
        self.assertIn("I heard you!", response)
        
        # Check if message was saved
        messages = list(Message.select())
        self.assertEqual(len(messages), 2) # User + Assistant
        self.assertEqual(messages[0].content, "Hello there")
        self.assertEqual(messages[1].content, "I heard you!")
        
        # Check if fact was extracted
        facts = list(UserFact.select())
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].fact_text, "User said hello")

if __name__ == '__main__':
    unittest.main()
