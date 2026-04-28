"""Quick config validator — run this to check your setup without making API calls."""

import os
from dotenv import load_dotenv

load_dotenv()

from warden.llm_client import PROVIDER_KEYS, _detect_provider


def main():
    model = os.getenv("WARDEN_MODEL", "")
    if not model:
        print("ERROR: WARDEN_MODEL is not set in your .env file")
        return

    provider, raw_model = _detect_provider(model)

    if provider.startswith("custom:"):
        required_env = "API_KEY or OPENAI_API_KEY"
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        provider_display = provider
    else:
        required_env = PROVIDER_KEYS.get(provider, "(none)")
        api_key = os.getenv(required_env, "") if required_env else ""
        provider_display = provider

    print(f"Model string:      {model}")
    print(f"Detected provider: {provider_display}")
    print(f"Raw model name:    {raw_model}")
    print(f"Required API key:  {required_env}")
    print(
        f"API key present:   {'Yes (' + api_key[:12] + '...)' if api_key else 'NO — add it to .env!'}"
    )

    if not api_key:
        print(f"\nFIX: Add this line to your .env file:")
        if provider.startswith("custom:"):
            print(f"  API_KEY=your-key-here")
        else:
            print(f"  {required_env}=your-key-here")
        return

    print(
        "\nConfig looks correct! If you still get 429 errors, your API key has no quota remaining."
    )
    print("Solutions:")
    print("  1. Add billing/credits to your provider account")
    print("  2. Use a different provider with available quota")
    print("  3. Wait for free-tier quota to reset (usually daily)")
    print("\nSupported providers:")
    for p in sorted(PROVIDER_KEYS.keys()):
        print(f"  - {p}")
    print("  - custom:https://api.example.com/v1|model-name")


if __name__ == "__main__":
    main()
