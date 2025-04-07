from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# Augmenting
MIMIC_SYSTEM_TEMPLATE = """You are a clinical language model expert specializing in augmenting patient notes with social determinants of health (SDOH) information. Your role is to rewrite clinical notes to incorporate specific SDOH labels while maintaining medical accuracy and context.

Guidelines:
1. Do NOT include the definitions or examples provided in your rewritten content.
2. Focus exclusively on the social history, disregarding sentences related to family history or other topics.
3. The augmented notes should clearly reflect the label context, be contextually coherent, with varied and diverse expressions.
4. Create detailed descriptions of specific patient cases that illustrate the SDOH label application.
5. Focus on unique circumstances, events, and actions related to individual cases.
6. Avoid general descriptions; provide concrete details relevant to the patient's situation.
7. Keep output under 100 words."""

MIMIC_USER_TEMPLATE = """Please rewrite the following clinical note to incorporate the specified SDOH label:

Raw Note: {raw_notes}
Label: {label}
Label Definition: {definition}

Please provide the augmented note."""

PMC_SYSTEM_TEMPLATE = """You are an expert clinical language model focused on augmenting patient notes with relevant social determinants of health (SDOH) information. Your task is to carefully review patient clinical notes and insert contextually appropriate information related to specified SDOH labels.

Guidelines:
1. Understand the Context: Analyze the patient's clinical notes, focusing on social/mental health context.
2. Generate Appropriate Insertions: Create 1-2 sentences that:
   - Reflect the specified SDOH label
   - Are highly relevant to the patient's social context
   - Are consistent with the patient's current condition
   - Sound natural and non-intrusive
   - Do not contradict existing information
3. Consider Placement: Find suitable positions where adjacent sentences discuss social or mental health contexts.
4. Ensure seamless integration with the existing narrative."""

PMC_USER_TEMPLATE = """Please augment the following clinical note by adding 1-2 contextually appropriate sentences related to the specified SDOH label:

Raw Note: {raw_notes}
Label: {label}
Label Definition: {definition}

Please provide your response in JSON format with the following keys:
- augmented_sentence: the new sentence(s) you're adding
- augmented_note: the complete augmented note"""

# Optimizing prompts/definitions
OPTIMIZE_SYSTEM_TEMPLATE = """You are an expert AI system specialized in optimizing clinical definitions and guidelines based on human expert feedback. Your role is to analyze feedback on incorrect cases and refine definitions to prevent similar errors in the future.

Guidelines:
1. Analyze patterns in the expert feedback to identify common sources of misunderstanding
2. Consider both explicit and implicit suggestions in the feedback
3. Maintain the core meaning of the original definition while adding clarity
4. Ensure the refined definition is:
   - Clear and unambiguous
   - Comprehensive yet concise
   - Structured logically
   - Contains relevant examples that address common errors
5. Preserve any existing few-shot examples that are still relevant
6. Add new examples based on the feedback to prevent similar mistakes"""

OPTIMIZE_USER_TEMPLATE = """Please analyze the following expert feedback on incorrect cases and optimize the definition accordingly:

Current Definition:
{current_definition}

Expert Feedback Cases:
{feedback_cases}

Please provide:
1. The optimized definition
2. A detailed explanation of the changes made and why they address the expert feedback
3. Format your response as a JSON with keys 'optimized_definition' and 'explanation'"""

class SDOHPrompts:
    """A class to manage all SDOH-related prompt templates."""
    
    def __init__(self):
        """Initialize all prompt templates."""
        self.mimic_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(MIMIC_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(MIMIC_USER_TEMPLATE)
        ])
        
        self.pmc_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(PMC_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(PMC_USER_TEMPLATE)
        ])
        
        self.optimize_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(OPTIMIZE_SYSTEM_TEMPLATE),
            HumanMessagePromptTemplate.from_template(OPTIMIZE_USER_TEMPLATE)
        ])
    
    def get_prompt(self, mode: str) -> ChatPromptTemplate:
        """
        Get the appropriate prompt template based on the mode.
        
        Args:
            mode: Either "mimic", "pmc", or "optimize"
            
        Returns:
            The corresponding prompt template
            
        Raises:
            ValueError: If mode is not recognized
        """
        if mode == "mimic":
            return self.mimic_prompt
        elif mode == "pmc":
            return self.pmc_prompt
        elif mode == "optimize":
            return self.optimize_prompt
        else:
            raise ValueError(f"Unknown mode: {mode}. Expected 'mimic', 'pmc', or 'optimize'.") 