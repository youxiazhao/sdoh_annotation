from langfuse.callback import CallbackHandler
from langchain_community.chat_models import ChatOpenAI
import pandas as pd
import os
import json
from json_repair import repair_json
from typing import Dict, Optional
import dotenv
from pathlib import Path
from prompts import SDOHPrompts
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage

class SDOHAugmenter:
    """A class to handle SDOH (Social Determinants of Health) note augmentation."""
    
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
        Initialize the SDOHAugmenter.
        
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
            temperature=1,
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

    def augment_note(self, raw_notes: str, label: str, mode: str = "mimic") -> str:
        """
        Augment a single note using either MIMIC or PMC mode.
        
        Args:
            raw_notes: The raw note text to augment
            label: The SDOH label to apply
            mode: Either "mimic" or "pmc"
            
        Returns:
            Augmented note text
        """
        prompt = self.prompts.get_prompt(mode)
        messages = prompt.format_messages(
            raw_notes=raw_notes,
            label=label,
            definition=self.definitions[label]
        )
        
        result = self.model.invoke(
            messages,
            config={"callbacks": [self.langfuse_handler]}
        ).content.strip()
        
        if mode == "pmc":
            result = json.loads(repair_json(result))
            return result['augmented_note']
        return result

    def process_batch(self, notes: list[dict], label: str, mode: str = "mimic") -> list[dict]:
        """
        Process a batch of notes.
        
        Args:
            notes: List of dictionaries containing notes to process
            label: The SDOH label to apply
            mode: Either "mimic" or "pmc"
            
        Returns:
            List of dictionaries with augmented notes
        """
        results = []
        for note in notes:
            augmented = self.augment_note(note['note'], label, mode)
            results.append({
                **note,
                'augmented_note': augmented
            })
        return results

def process_csv_file(input_file: str, output_file: str, label: str, mode: str = "mimic", batch_size: int = 100):
    """
    Process a CSV file in batches.
    
    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
        label: SDOH label to apply
        mode: Either "mimic" or "pmc"
        batch_size: Number of records to process in each batch
    """
    augmenter = SDOHAugmenter()
    
    # Read input CSV
    df = pd.read_csv(input_file)
    total_records = len(df)
    
    # Process in batches
    for i in range(0, total_records, batch_size):
        batch = df.iloc[i:i+batch_size].to_dict('records')
        processed_batch = augmenter.process_batch(batch, label, mode)
        
        # Convert processed batch back to DataFrame and save
        batch_df = pd.DataFrame(processed_batch)
        if i == 0:
            batch_df.to_csv(output_file, index=False)
        else:
            batch_df.to_csv(output_file, mode='a', header=False, index=False)
        
        print(f'Processed {min(i+batch_size, total_records)}/{total_records} records')

if __name__ == "__main__":
    # Test single note augmentation
    def test_single_note():
        """Test augmentation on a single note."""
        augmenter = SDOHAugmenter()
        
        # Test note
        test_note = """Patient reports significant financial strain due to recent job loss. 
        Unable to afford basic household items and has been relying on food banks."""
        test_label = 't2_MaterialHardship'
        
        print("\n=== Original Note ===")
        print(test_note)
        
        # Augment the note
        print("\n=== Augmented Note ===")
        result = augmenter.augment_note(
            raw_notes=test_note,
            label=test_label,
            mode="pmc"
        )
        print(result)
        print("\n=== Test completed ===")
    
    # Run the test
    test_single_note()
    
    # Example usage for processing a CSV file
    # process_csv_file(
    #     input_file='raw_notes/pmc_notes_split/t2_MaterialHardship.csv',
    #     output_file='augmented_results/pmc/t2_MaterialHardship.csv',
    #     label='t2_MaterialHardship',
    #     mode="pmc"
    # )

