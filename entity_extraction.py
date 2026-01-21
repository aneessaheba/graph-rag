# LLM-Based Entity and Relationship Extraction with Gemini
# Install: pip install langchain langchain-google-genai

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
import os

# Step 1: Initialize the Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3-pro-preview",  # Gemini 3 Pro Preview model
    temperature=0,  # 0 = deterministic, consistent results
    google_api_key=os.getenv("GOOGLE_API_KEY")  # Your Gemini API key
)

# Step 2: Create the Extraction Prompt
extraction_prompt = PromptTemplate(
    template="""You are an expert at extracting entities and relationships from text.

Text: {text}

Extract:
1. All important entities (people, places, organizations, concepts)
2. The relationships between these entities

Format your response EXACTLY like this:

ENTITIES:
- Entity Name (Type)
- Entity Name (Type)

RELATIONSHIPS:
- Source Entity -> RELATIONSHIP_TYPE -> Target Entity
- Source Entity -> RELATIONSHIP_TYPE -> Target Entity

Rules:
- Only extract factual relationships explicitly stated in the text
- Use clear, ALL_CAPS relationship types (e.g., FOUNDED, LOCATED_IN, WORKS_AT)
- Each relationship must connect exactly two entities
- Be specific and accurate

Now extract from the text above:""",
    input_variables=["text"]
)

# Step 3: Function to Extract Entities and Relationships
def extract_from_text(text: str):
    """Extract entities and relationships using LLM"""
    
    # Create the prompt with our text
    prompt = extraction_prompt.format(text=text)
    
    # Send to LLM
    response = llm.invoke(prompt)
    
    # Return the response
    return response.content

# Step 4: Parse the LLM Response into Structured Data
def parse_extraction(response: str):
    """Parse the LLM's text response into Python lists"""
    
    entities = []
    relationships = []
    
    lines = response.strip().split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        
        # Detect which section we're in
        if 'ENTITIES:' in line:
            current_section = 'entities'
        elif 'RELATIONSHIPS:' in line:
            current_section = 'relationships'
        elif line.startswith('-'):
            # Extract the content after the dash
            content = line[1:].strip()
            
            if current_section == 'entities':
                entities.append(content)
            elif current_section == 'relationships':
                relationships.append(content)
    
    return {
        'entities': entities,
        'relationships': relationships
    }

# Step 5: Complete Extraction Pipeline
def extract_and_parse(text: str):
    """Complete pipeline: extract and parse in one go"""
    
    print("📝 Input Text:")
    print(f"   {text}\n")
    
    print("🤖 Sending to Gemini for extraction...\n")
    raw_response = extract_from_text(text)
    
    print("📤 Gemini Response:")
    print(raw_response)
    print("\n" + "="*60 + "\n")
    
    parsed = parse_extraction(raw_response)
    
    print("✅ Parsed Entities:")
    for entity in parsed['entities']:
        print(f"   • {entity}")
    
    print("\n✅ Parsed Relationships:")
    for rel in parsed['relationships']:
        print(f"   • {rel}")
    
    return parsed


# ============================================
# EXAMPLES - Try these!
# ============================================

if __name__ == "__main__":
    
    # Example 1: Simple text
    print("EXAMPLE 1: Simple Biographical Text")
    print("="*60)
    
    text1 = """
    Marie Curie was a physicist and chemist who conducted pioneering 
    research on radioactivity. She was born in Warsaw, Poland. 
    Marie Curie won the Nobel Prize in Physics in 1903 and the Nobel 
    Prize in Chemistry in 1911.
    """
    
    result1 = extract_and_parse(text1)
    
    print("\n\n" + "="*60)
    print("EXAMPLE 2: Business Text")
    print("="*60)
    
    text2 = """
    Microsoft was founded by Bill Gates and Paul Allen in 1975. 
    The company is headquartered in Redmond, Washington. 
    Microsoft develops the Windows operating system and Office software suite.
    """
    
    result2 = extract_and_parse(text2)
    
    # Now you try! Uncomment and add your own text:
    
    # print("\n\n" + "="*60)
    # print("YOUR EXAMPLE:")
    # print("="*60)
    
    # your_text = """
    # Add your own text here to test!
    # """
    
    # your_result = extract_and_parse(your_text)