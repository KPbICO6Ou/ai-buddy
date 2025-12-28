#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import os
import argparse
import logging
import signal
from dotenv import load_dotenv

load_dotenv(override=True)

# Configuration
# Ollama Configuration
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3")
VISION_MODEL = os.getenv("VISION_MODEL", "llava")

# Application Configuration
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "20"))
DATABASE = os.getenv("DATABASE", "db.sqlite3")
PROMT_TEMPLATE = os.getenv("PROMT_TEMPLATE", "PROMT.j2")

# Character Configuration
CHARACTER_FILE = os.getenv("CHARACTER_FILE", "CHARACTER.txt")

def load_character():
    """Load character content from file.
    
    Returns:
        str: Character content from file, or default message if file not found.
    """
    try:
        with open(CHARACTER_FILE, 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        return "You are a helpful AI assistant."

CHARACTER_CONTENT = load_character()

# Configure logging
logging.basicConfig(
    handlers=[
        logging.StreamHandler(sys.stderr),
    ],
    level=logging.WARNING,
    format="%(asctime)s.%(msecs)03d [%(levelname)s]: (%(name)s.%(funcName)s) - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

def signal_handler(sig, frame):
    """Handle interrupt signals (Ctrl+C) gracefully.
    
    Args:
        sig: Signal number.
        frame: Current stack frame.
    """
    print("\nExiting...")
    sys.exit(0)

def main():
    """Main entry point for the AI Buddy application.
    
    Handles command-line arguments, initializes database, and starts
    either CLI mode (--list, --message) or GUI mode.
    """
    from PySide6 import QtWidgets, QtCore
    from gui import ChatWindow
    from database import initialize_db
    from ollama import OllamaClient
    
    # Handle Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)

    parser = argparse.ArgumentParser(description="AI Buddy Application")
    parser.add_argument("--list", action="store_true", help="List available models on the server")
    parser.add_argument("--message", type=str, help="Send a message to the AI and print the response")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    
    args = parser.parse_args()

    # Setup logging level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug logging enabled")

    # Ensure DB is ready
    initialize_db()
    
    client = OllamaClient()

    if args.list:
        models = client.list_models()
        print("Available Models:")
        for model in models:
            print(f"- {model}")
        return

    if args.message:
        response = client.chat(args.message)
        print(response)
        return

    # Start GUI if no CLI commands
    app = QtWidgets.QApplication(sys.argv)
    
    # Allow Ctrl+C to work in GUI mode by letting Python interpreter run periodically
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: None)
    timer.start(100)
    
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
