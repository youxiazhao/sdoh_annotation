from typing import List, Dict, Optional
import json
from langchain_openai import ChatOpenAI
from langfuse.callback import CallbackHandler
import os
import dotenv
from prompts import SDOHPrompts
from json_repair import repair_json
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage

class DefinitionOptimizer:
    """A class to optimize SDOH definitions based on expert feedback."""
    
    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        definitions_path: str = "definition.json",
        openai_api_key: Optional[str] = None,
        langfuse_public_key: Optional[str] = None,
        langfuse_secret_key: Optional[str] = None,
        langfuse_host: Optional[str] = None
    ):
        """
        Initialize the DefinitionOptimizer.
        
        Args:
            model_name: The name of the OpenAI model to use
            definitions_path: Path to the SDOH definitions JSON file
            openai_api_key: OpenAI API key (will load from env if not provided)
            langfuse_public_key: Langfuse public key (will load from env if not provided)
            langfuse_secret_key: Langfuse secret key (will load from env if not provided)
            langfuse_host: Langfuse host (will load from env if not provided)
        """
        dotenv.load_dotenv()
        
        # Load configurations
        self.model_name = model_name
        with open(definitions_path, 'r') as f:
            self.definitions = json.load(f)
            
        # Setup API keys
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        
        # Initialize LangChain model
        self.model = ChatOpenAI(
            model=self.model_name,
            temperature=0,  # Use lower temperature for more consistent results
            api_key=self.openai_api_key
        )
        
        # Setup Langfuse handler
        self.langfuse_handler = CallbackHandler(
            public_key=langfuse_public_key or os.getenv('LANGFUSE_PUBLIC_KEY'),
            secret_key=langfuse_secret_key or os.getenv('LANGFUSE_SECRET_KEY'),
            host=langfuse_host or os.getenv('LANGFUSE_HOST')
        )
        
        # Initialize prompts
        self.prompts = SDOHPrompts()
    
    def format_feedback_cases(self, feedback_cases: List[Dict[str, str]]) -> str:
        """
        Format feedback cases into a string for the prompt.
        
        Args:
            feedback_cases: List of dictionaries containing note, label, and feedback
            
        Returns:
            Formatted string of feedback cases
        """
        formatted_cases = []
        for i, case in enumerate(feedback_cases, 1):
            formatted_case = f"Case {i}:\n"
            formatted_case += f"Note: {case['note']}\n"
            formatted_case += f"Label: {case['label']}\n"
            formatted_case += f"Expert Feedback: {case['feedback']}\n"
            formatted_cases.append(formatted_case)
        
        return "\n".join(formatted_cases)
    
    def optimize_definition(self, label: str, feedback_cases: List[Dict[str, str]]) -> Dict[str, str]:
        """
        Optimize a definition based on expert feedback.
        
        Args:
            label: The SDOH label to optimize
            feedback_cases: List of dictionaries containing note, label, and feedback
            
        Returns:
            Dictionary containing optimized definition and explanation
        """
        if label not in self.definitions:
            raise ValueError(f"Unknown label: {label}")
        
        current_definition = self.definitions[label]
        formatted_feedback = self.format_feedback_cases(feedback_cases)
        
        prompt = self.prompts.get_prompt("optimize")
        messages = prompt.format_messages(
            current_definition=current_definition,
            feedback_cases=formatted_feedback
        )
        
        result = self.model.invoke(
            messages,
            config={"callbacks": [self.langfuse_handler]}
        ).content.strip()
        
        try:
            return json.loads(repair_json(result))
        except json.JSONDecodeError as e:
            print(f"Error parsing response: {result}")
            raise e

def main():
    # Example usage
    optimizer = DefinitionOptimizer(model_name="gpt-4o-mini")  # Using GPT-4 for better results
    
    # Example feedback cases
    feedback_cases = [
        {
            "note": "Patient lives in a small apartment with poor ventilation and broken heating.",
            "label": "t1_InadequateHousing",
            "feedback": "False, The model missed identifying this as inadequate housing despite clear indicators of heating and ventilation issues."
        },
        {
            "note": "Patient's residence has multiple maintenance issues including leaky roof and faulty wiring.",
            "label": "t1_InadequateHousing",
            "feedback": "False, The model should have recognized these maintenance problems as signs of inadequate housing."
        }
    ]
    
    try:
        # Optimize definition
        result = optimizer.optimize_definition("t1_InadequateHousing", feedback_cases)
        
        print("\n=== Original Definition ===")
        print(optimizer.definitions["t1_InadequateHousing"])
        print("\n=== Optimized Definition ===")
        print(result["optimized_definition"])
        print("\n=== Explanation of Changes ===")
        print(result["explanation"])
    except Exception as e:
        print(f"Error occurred: {str(e)}")

if __name__ == "__main__":
    main()
