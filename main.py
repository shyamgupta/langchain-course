import os

from dotenv import load_dotenv

# Executing this will load .env file, look for env variables in it, and load their values
load_dotenv()


def main():
    print("Hello from langchain-course!")
    # Verify if API key is accessible
    # print(os.environ.get("OPENAI_API_KEY"))


if __name__ == "__main__":
    main()
