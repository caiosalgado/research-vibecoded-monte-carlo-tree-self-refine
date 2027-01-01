#!/usr/bin/env python3
"""
AISuite Client Class
A simple wrapper for AISuite with configurable prompts and response handling
"""

import aisuite as ai
from .constants import DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, DEFAULT_TEMPERATURE, OLLAMA_TIMEOUT


class LLMError(RuntimeError):
    """The model could not be reached or returned nothing"""


class AISuiteClient:
    def __init__(self, model=DEFAULT_MODEL, system_prompt=DEFAULT_SYSTEM_PROMPT, temperature=DEFAULT_TEMPERATURE):
        """
        Initialize the AISuite client
        
        Args:
            model (str): Model to use in format "provider:model-name"
            system_prompt (str): System prompt for the AI
            temperature (float): Temperature for response generation
        """
        self.client = ai.Client()
        self.client.configure({
            "ollama": {
                "timeout": OLLAMA_TIMEOUT,
            }
        })
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
    
    def set_system_prompt(self, prompt):
        """Set the system prompt"""
        self.system_prompt = prompt
    
    def set_model(self, model):
        """Set the model to use"""
        self.model = model
    
    def respond(self, user_prompt, print_response=False):
        """
        Get response from the AI model
        
        Args:
            user_prompt (str): User's message/question
            print_response (bool): Whether to print the response
            
        Returns:
            str: The AI's response
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature
            )
            
            ai_response = response.choices[0].message.content
            
            if print_response:
                print("--------------------------------")
                print("AI Response:")
                print(ai_response)
                print("--------------------------------")

        except Exception as e:
            # Returning the error as text would make the search treat it as an answer
            raise LLMError(f"{self.model}: {e}") from e

        if not ai_response or not ai_response.strip():
            raise LLMError(f"{self.model} returned an empty response")
        return ai_response


def main():
    """Test the AISuiteClient class"""
    print("Testing AISuiteClient...")
    
    # Create client
    client = AISuiteClient()
    
    # Test basic response
    response = client.respond("Hello! Tell me a short joke.", print_response=True)
    print(f"Returned: {len(response)} characters")
    
    # Test with custom system prompt
    client.set_system_prompt("You are a helpful coding assistant. Be concise.")
    response = client.respond("What is Python?", print_response=False)
    print(f"Silent response: {response[:50]}...")


if __name__ == "__main__":
    main() 