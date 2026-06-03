"""Project configuration and environment loading."""

from os import getenv

from dotenv import load_dotenv

load_dotenv()

MAX_AGENT_STEPS = 25
MAX_RETRIES = 3
ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
ANTHROPIC_API_KEY = getenv("ANTHROPIC_API_KEY")
LOG_LEVEL = "INFO"
OUTPUT_DIR = "outputs/"
PATIENTS_DIR = "patients/"
