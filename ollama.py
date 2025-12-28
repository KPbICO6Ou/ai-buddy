#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import requests
import json
import base64
from datetime import datetime
from main import OLLAMA_URL, CHAT_MODEL, VISION_MODEL, CHARACTER_CONTENT, PROMT_TEMPLATE
from database import UserFact, LLMFact, Message
from jinja2 import Template
import logging

logger = logging.getLogger(__name__)


def load_system_prompt():
    """Load and parse the system prompt template from file.
    
    Returns:
        Template: Jinja2 template object for rendering system prompts.
    """
    with open(PROMT_TEMPLATE, 'r') as f:
        return Template(f.read())

SYSTEM_PROMPT_TEMPLATE = load_system_prompt()


class OllamaClient:
    """Client for interacting with Ollama API for chat and vision tasks."""
    
    def __init__(self):
        """Initialize Ollama client with configuration from main module."""
        self.base_url = OLLAMA_URL
        self.chat_model = CHAT_MODEL
        self.vision_model = VISION_MODEL
        logger.info(f"Ollama Client initialized with URL: {self.base_url}")

    def list_models(self):
        """Retrieve list of available models from Ollama server.
        
        Returns:
            list: List of model names available on the server. Returns empty list on error.
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
            return [m["name"] for m in models]
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to list models: {e}")
            return []

    def _generate(self, model, prompt, images=None):
        """Generate text response from Ollama API.
        
        Args:
            model (str): Name of the model to use for generation.
            prompt (str): Text prompt to send to the model.
            images (list, optional): List of base64-encoded image data for vision models.
        
        Returns:
            str: Generated response text, or error message if request fails.
        """
        url = f"{self.base_url}/api/generate"
        data = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }
        if images:
            data["images"] = images
        
        logger.debug(f"Sending request to {url}")
        logger.debug(f"Prompt: {prompt}")
        
        try:
            response = requests.post(url, json=data)
            logger.debug(f"Response Status: {response.status_code} {response.reason}")
            logger.debug(f"Response Text: {response.text}")
            
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.exceptions.RequestException as e:
            logger.error(f"Error communicating with Ollama: {e}")
            return f"Error communicating with Ollama: {e}"

    def analyze_image(self, image_path):
        """Analyze an image and generate a text description.
        
        Args:
            image_path (str): Path to the image file to analyze.
        
        Returns:
            str: Text description of the image.
        """
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        
        prompt = "Describe this image in detail for a blind friend."
        return self._generate(self.vision_model, prompt, images=[image_data])

    def retrieve_context(self, query):
        """Retrieve relevant context from database for RAG (Retrieval-Augmented Generation).
        
        Currently implements simple retrieval by fetching the last 20 facts.
        In a production system, this would use embeddings or keyword search.
        
        Args:
            query (str): User query (currently unused, kept for future implementation).
        
        Returns:
            tuple: Two lists - (user_facts, llm_facts) containing the retrieved facts.
        """
        user_facts = UserFact.select().order_by(UserFact.created_at.desc()).limit(20)
        llm_facts = LLMFact.select().order_by(LLMFact.created_at.desc()).limit(20)
        return list(user_facts), list(llm_facts)

    def extract_memories(self, response_text):
        """Extract memory annotations from LLM response and save them to database.
        
        Looks for [MEMORY:USER] and [MEMORY:SELF] tags in the response,
        extracts the memory text, saves it to the database, and removes
        the memory tags from the final response.
        
        Handles various formats:
        - [MEMORY:USER]text[END_MEMORY] (inline)
        - [MEMORY:USER]\ntext\n[END_MEMORY] (multiline)
        - [MEMORY:USER]\ntext (without closing tag, until next tag or end)
        
        Args:
            response_text (str): Raw response text from LLM that may contain memory tags.
        
        Returns:
            str: Clean response text with memory tags and content removed.
        """
        import re
        
        user_memories = []
        self_memories = []
        
        # Pattern to match memory blocks with flexible format
        # Matches [MEMORY:USER] or [MEMORY:SELF] followed by content until [END_MEMORY] or next memory tag
        user_pattern = r'\[MEMORY:USER\](.*?)(?:\[END_MEMORY\]|(?=\[MEMORY:|$))'
        self_pattern = r'\[MEMORY:SELF\](.*?)(?:\[END_MEMORY\]|(?=\[MEMORY:|$))'
        
        # Find all user memories
        for match in re.finditer(user_pattern, response_text, re.DOTALL):
            memory_text = match.group(1).strip()
            if memory_text:
                user_memories.append(memory_text)
        
        # Find all self memories
        for match in re.finditer(self_pattern, response_text, re.DOTALL):
            memory_text = match.group(1).strip()
            if memory_text:
                self_memories.append(memory_text)
        
        # Remove all memory blocks from response
        clean_response = re.sub(user_pattern, '', response_text, flags=re.DOTALL)
        clean_response = re.sub(self_pattern, '', clean_response, flags=re.DOTALL)
        
        # Remove any remaining memory tags (standalone tags)
        clean_response = re.sub(r'\[MEMORY:USER\]', '', clean_response)
        clean_response = re.sub(r'\[MEMORY:SELF\]', '', clean_response)
        clean_response = re.sub(r'\[END_MEMORY\]', '', clean_response)
        
        # Clean up multiple empty lines
        clean_response = re.sub(r'\n\s*\n\s*\n+', '\n\n', clean_response)
        
        # Save memories
        for mem in user_memories:
            UserFact.create(fact_text=mem)
        for mem in self_memories:
            LLMFact.create(fact_text=mem)
            
        return clean_response.strip()

    def chat(self, user_input, image_path=None):
        """Process a chat message and generate a response.
        
        This is the main chat method that:
        1. Analyzes image if provided
        2. Retrieves context from database (RAG)
        3. Builds system prompt with character and context
        4. Gets recent chat history
        5. Generates response from LLM
        6. Extracts and saves memories
        7. Saves messages to database
        
        Args:
            user_input (str): User's message text.
            image_path (str, optional): Path to image file if user attached an image.
        
        Returns:
            str: Final cleaned response text to display to user.
        """
        # 1. Analyze image if present
        image_context = ""
        if image_path:
            description = self.analyze_image(image_path)
            image_context = f"\n[User sent an image. Description: {description}]"

        # 2. Retrieve Context (RAG)
        user_facts, llm_facts = self.retrieve_context(user_input)

        # 3. Build Prompt
        system_prompt = SYSTEM_PROMPT_TEMPLATE.render(
            character_content=CHARACTER_CONTENT,
            current_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
            user_facts=user_facts,
            llm_facts=llm_facts
        )

        # Get recent chat history
        history = Message.select().order_by(Message.timestamp.desc()).limit(10)
        # Reverse to chronological order
        history = list(history)[::-1]
        
        full_prompt = system_prompt + "\n### Chat History:\n"
        for msg in history:
            full_prompt += f"{msg.role}: {msg.content}\n"
        
        full_prompt += f"User: {user_input}{image_context}\nAssistant:"

        # 4. Generate Response
        raw_response = self._generate(self.chat_model, full_prompt)
        logger.debug(f"Raw response: {raw_response[:200]}...")  # Log first 200 chars

        # 5. Extract Memories and Clean Response
        final_response = self.extract_memories(raw_response)
        logger.debug(f"Final response after memory extraction: {final_response[:200]}...")  # Log first 200 chars

        # 6. Save Messages
        Message.create(role="user", content=user_input, has_image=bool(image_path), image_path=image_path)
        Message.create(role="Assistant", content=final_response)

        return final_response

