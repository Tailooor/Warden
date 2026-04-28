"""Entry point to run Warden without installation.

Usage:
    python main.py my_app.py
    python main.py my_app.py --format json
    python main.py my_app.py --model openai:gpt-4.1-mini
"""

from dotenv import load_dotenv

# Load environment variables from .env file automatically
load_dotenv()

from warden.cli import main

if __name__ == "__main__":
    main()
