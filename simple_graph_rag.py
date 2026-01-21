# Simple Graph RAG: Text → Entities → Graph
# Install: pip install langchain langchain-google-genai networkx matplotlib

from langchain_google_genai import ChatGoogleGenerativeAI
import networkx as nx
import matplotlib.pyplot as plt
import os

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3-pro-preview",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Create empty graph
graph = nx.DiGraph()

# ============================================
# STEP 1: EXTRACT ENTITIES AND RELATIONSHIPS
# ============================================

def extract_entities_and_relations(text):
    """Extract entities and relationships from text using Gemini"""
    
    prompt = f"""Extract entities and relationships from this text.

Text: {text}

Format:
ENTITIES:
- Entity Name (Type)

RELATIONSHIPS:
- Source -> RELATION -> Target

Extract:"""
    
    response = llm.invoke(prompt)
    return response.content


# ============================================
# STEP 2: PARSE AND BUILD GRAPH
# ============================================

def parse_and_build_graph(extraction_result):
    """Parse extraction and add to graph"""
    
    lines = extraction_result.strip().split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        
        if 'ENTITIES:' in line:
            current_section = 'entities'
        elif 'RELATIONSHIPS:' in line:
            current_section = 'relationships'
        elif line.startswith('-'):
            content = line[1:].strip()
            
            if current_section == 'entities' and '(' in content:
                # Parse: "Entity Name (Type)"
                name = content.split('(')[0].strip()
                entity_type = content.split('(')[1].strip(')')
                graph.add_node(name, type=entity_type)
                print(f"  Added node: {name} ({entity_type})")
            
            elif current_section == 'relationships' and '->' in content:
                # Parse: "Source -> RELATION -> Target"
                parts = content.split('->')
                if len(parts) == 3:
                    source = parts[0].strip()
                    relation = parts[1].strip()
                    target = parts[2].strip()
                    graph.add_edge(source, target, relation=relation)
                    print(f"  Added edge: {source} --{relation}--> {target}")


# ============================================
# STEP 3: VISUALIZE GRAPH
# ============================================

def visualize_graph():
    """Create a visual representation"""
    
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(graph, k=2)
    
    # Draw
    nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=3000)
    nx.draw_networkx_edges(graph, pos, arrows=True, arrowsize=20, width=2)
    nx.draw_networkx_labels(graph, pos, font_size=10, font_weight='bold')
    
    # Edge labels
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(graph, pos, edge_labels, font_size=8)
    
    plt.title("Knowledge Graph", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('graph.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graph saved as 'graph.png'")
    plt.close()


# ============================================
# STEP 4: QUERY THE GRAPH
# ============================================

def query_graph(question):
    """Answer a question using the knowledge graph"""
    
    print("\n" + "="*60)
    print("QUERYING THE GRAPH")
    print("="*60)
    print(f"Question: {question}")
    
    # Step 1: Extract key entities from question
    print("\n🔍 Finding relevant information...")
    entity_prompt = f"Extract the main entity names from this question (comma separated): {question}"
    entities_response = llm.invoke(entity_prompt)
    query_entities = [e.strip() for e in entities_response.content.split(',')]
    print(f"Key entities: {query_entities}")
    
    # Step 2: Find matching nodes in graph
    relevant_nodes = set()
    for entity in query_entities:
        for node in graph.nodes():
            if entity.lower() in node.lower():
                relevant_nodes.add(node)
                # Add neighbors too
                for neighbor in graph.neighbors(node):
                    relevant_nodes.add(neighbor)
    
    print(f"Found {len(relevant_nodes)} relevant nodes in graph")
    
    # Step 3: Build context from graph
    context_parts = ["Graph information:"]
    for node in relevant_nodes:
        node_type = graph.nodes[node].get('type', 'Unknown')
        context_parts.append(f"- {node} ({node_type})")
        
        # Add relationships
        for neighbor in graph.neighbors(node):
            if neighbor in relevant_nodes:
                relation = graph.edges[node, neighbor].get('relation', 'RELATED')
                context_parts.append(f"  → {relation} → {neighbor}")
    
    context = "\n".join(context_parts)
    
    # Step 4: Generate answer using LLM + graph context
    print("\n💭 Generating answer...")
    answer_prompt = f"""Based on this knowledge graph:

{context}

Question: {question}

Answer the question clearly and concisely based on the graph information above."""
    
    response = llm.invoke(answer_prompt)
    
    print("\n" + "="*60)
    print("ANSWER:")
    print("="*60)
    print(response.content)
    print("="*60)
    
    return response.content


# ============================================
# MAIN: PUT YOUR TEXT HERE
# ============================================

if __name__ == "__main__":
    
    # YOUR TEXT INPUT HERE
    text = """
    Steve Jobs founded Apple in 1976. Apple is headquartered in Cupertino, 
    California. Steve Jobs also founded Pixar. Pixar created Toy Story.
    """
    
    print("="*60)
    print("BUILDING GRAPH FROM TEXT")
    print("="*60)
    
    print(f"\nInput text:\n{text}")
    
    # Step 1: Extract
    print("\n1️⃣ Extracting entities and relationships...")
    extraction = extract_entities_and_relations(text)
    print(extraction)
    
    # Step 2: Build graph
    print("\n2️⃣ Building graph...")
    parse_and_build_graph(extraction)
    
    # Show stats
    print("\n3️⃣ Graph Statistics:")
    print(f"  Nodes: {graph.number_of_nodes()}")
    print(f"  Edges: {graph.number_of_edges()}")
    
    # Step 3: Visualize
    print("\n4️⃣ Creating visualization...")
    visualize_graph()
    
    # Step 4: Query the graph
    print("\n" + "="*60)
    print("NOW LET'S QUERY THE GRAPH!")
    print("="*60)
    
    questions = [
        "What did Steve Jobs found?",
        "Where is Apple headquartered?",
        "What did Pixar create?",
        "When was Apple founded?"
    ]
    
    for question in questions:
        query_graph(question)
        print("\n")
    
    print("="*60)
    print("✅ COMPLETE!")
    print("="*60)
  