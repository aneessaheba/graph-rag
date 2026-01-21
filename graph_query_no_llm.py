# Graph RAG with Direct Graph Querying (No LLM for answers)
# LLM only used for extraction, not for answering
# Install: pip install langchain langchain-google-genai networkx matplotlib

from langchain_google_genai import ChatGoogleGenerativeAI
import networkx as nx
import matplotlib.pyplot as plt
import os

# Initialize Gemini (only for extraction)
llm = ChatGoogleGenerativeAI(
    model="gemini-3-pro-preview",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Create empty graph
graph = nx.DiGraph()

# ============================================
# EXTRACTION (Still needs LLM)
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
                name = content.split('(')[0].strip()
                entity_type = content.split('(')[1].strip(')')
                graph.add_node(name, type=entity_type)
                print(f"  Added node: {name} ({entity_type})")
            
            elif current_section == 'relationships' and '->' in content:
                parts = content.split('->')
                if len(parts) == 3:
                    source = parts[0].strip()
                    relation = parts[1].strip()
                    target = parts[2].strip()
                    graph.add_edge(source, target, relation=relation)
                    print(f"  Added edge: {source} --{relation}--> {target}")

# ============================================
# DIRECT GRAPH QUERYING (NO LLM!)
# ============================================

def find_entity_in_graph(entity_name):
    """Find entity in graph (fuzzy match)"""
    entity_name_lower = entity_name.lower()
    for node in graph.nodes():
        if entity_name_lower in node.lower() or node.lower() in entity_name_lower:
            return node
    return None

def query_what_founded(entity):
    """Query: What did X found?"""
    node = find_entity_in_graph(entity)
    if not node:
        return f"❌ '{entity}' not found in graph"
    
    founded = []
    for neighbor in graph.neighbors(node):
        relation = graph.edges[node, neighbor].get('relation', '')
        if 'FOUND' in relation:
            founded.append(neighbor)
    
    if founded:
        return f"✅ {node} founded: {', '.join(founded)}"
    else:
        return f"❌ No 'founded' relationships found for {node}"

def query_where_located(entity):
    """Query: Where is X located/headquartered?"""
    node = find_entity_in_graph(entity)
    if not node:
        return f"❌ '{entity}' not found in graph"
    
    locations = []
    for neighbor in graph.neighbors(node):
        relation = graph.edges[node, neighbor].get('relation', '')
        if 'LOCATED' in relation or 'HEADQUARTERED' in relation:
            locations.append(neighbor)
    
    if locations:
        return f"✅ {node} is located in: {', '.join(locations)}"
    else:
        return f"❌ No location information found for {node}"

def query_what_created(entity):
    """Query: What did X create?"""
    node = find_entity_in_graph(entity)
    if not node:
        return f"❌ '{entity}' not found in graph"
    
    created = []
    for neighbor in graph.neighbors(node):
        relation = graph.edges[node, neighbor].get('relation', '')
        if 'CREATE' in relation or 'MADE' in relation:
            created.append(neighbor)
    
    if created:
        return f"✅ {node} created: {', '.join(created)}"
    else:
        return f"❌ No 'created' relationships found for {node}"

def query_when_founded(entity):
    """Query: When was X founded?"""
    node = find_entity_in_graph(entity)
    if not node:
        return f"❌ '{entity}' not found in graph"
    
    dates = []
    for neighbor in graph.neighbors(node):
        relation = graph.edges[node, neighbor].get('relation', '')
        node_type = graph.nodes[neighbor].get('type', '')
        if 'FOUNDED_IN' in relation or node_type == 'Date':
            dates.append(neighbor)
    
    if dates:
        return f"✅ {node} was founded in: {dates[0]}"
    else:
        return f"❌ No founding date found for {node}"

def query_all_relationships(entity):
    """Query: Show all relationships for X"""
    node = find_entity_in_graph(entity)
    if not node:
        return f"❌ '{entity}' not found in graph"
    
    relationships = []
    for neighbor in graph.neighbors(node):
        relation = graph.edges[node, neighbor].get('relation', 'RELATED')
        relationships.append(f"  → {relation} → {neighbor}")
    
    if relationships:
        result = f"✅ {node}'s relationships:\n" + "\n".join(relationships)
        return result
    else:
        return f"❌ {node} has no outgoing relationships"

def find_path_between(entity1, entity2):
    """Query: How is X connected to Y?"""
    node1 = find_entity_in_graph(entity1)
    node2 = find_entity_in_graph(entity2)
    
    if not node1:
        return f"❌ '{entity1}' not found in graph"
    if not node2:
        return f"❌ '{entity2}' not found in graph"
    
    try:
        path = nx.shortest_path(graph, node1, node2)
        
        # Build path with relations
        path_str = [path[0]]
        for i in range(len(path) - 1):
            relation = graph.edges[path[i], path[i+1]].get('relation', 'RELATED')
            path_str.append(f"--{relation}-->")
            path_str.append(path[i+1])
        
        return f"✅ Path: {' '.join(path_str)}"
    except nx.NetworkXNoPath:
        return f"❌ No path found between {node1} and {node2}"

def list_all_entities():
    """List all entities in the graph"""
    if graph.number_of_nodes() == 0:
        return "❌ Graph is empty"
    
    entities_by_type = {}
    for node, data in graph.nodes(data=True):
        node_type = data.get('type', 'Unknown')
        if node_type not in entities_by_type:
            entities_by_type[node_type] = []
        entities_by_type[node_type].append(node)
    
    result = "✅ All entities in graph:\n"
    for node_type, nodes in entities_by_type.items():
        result += f"\n  {node_type}:\n"
        for node in nodes:
            result += f"    - {node}\n"
    
    return result

# ============================================
# VISUALIZATION
# ============================================

def visualize_graph():
    """Create a visual representation"""
    
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(graph, k=2)
    
    nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=3000)
    nx.draw_networkx_edges(graph, pos, arrows=True, arrowsize=20, width=2)
    nx.draw_networkx_labels(graph, pos, font_size=10, font_weight='bold')
    
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(graph, pos, edge_labels, font_size=8)
    
    plt.title("Knowledge Graph", fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('graph.png', dpi=300, bbox_inches='tight')
    print("\n✅ Graph saved as 'graph.png'")
    plt.close()

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    
    # YOUR TEXT INPUT
    text = """
    Steve Jobs founded Apple in 1976. Apple is headquartered in Cupertino, 
    California. Steve Jobs also founded Pixar. Pixar created Toy Story.
    """
    
    print("="*60)
    print("BUILDING GRAPH FROM TEXT")
    print("="*60)
    
    print(f"\nInput text:\n{text}")
    
    # Extract and build graph
    print("\n1️⃣ Extracting entities and relationships...")
    extraction = extract_entities_and_relations(text)
    print(extraction)
    
    print("\n2️⃣ Building graph...")
    parse_and_build_graph(extraction)
    
    print("\n3️⃣ Graph Statistics:")
    print(f"  Nodes: {graph.number_of_nodes()}")
    print(f"  Edges: {graph.number_of_edges()}")
    
    print("\n4️⃣ Creating visualization...")
    visualize_graph()
    
    # DIRECT GRAPH QUERIES (NO LLM!)
    print("\n" + "="*60)
    print("QUERYING THE GRAPH (DIRECT - NO LLM)")
    print("="*60)
    
    print("\n📋 List all entities:")
    print(list_all_entities())
    
    print("\n" + "="*60)
    print("QUESTION 1: What did Steve Jobs found?")
    print("="*60)
    print(query_what_founded("Steve Jobs"))
    
    print("\n" + "="*60)
    print("QUESTION 2: Where is Apple headquartered?")
    print("="*60)
    print(query_where_located("Apple"))
    
    print("\n" + "="*60)
    print("QUESTION 3: What did Pixar create?")
    print("="*60)
    print(query_what_created("Pixar"))
    
    print("\n" + "="*60)
    print("QUESTION 4: When was Apple founded?")
    print("="*60)
    print(query_when_founded("Apple"))
    
    print("\n" + "="*60)
    print("QUESTION 5: Show all relationships for Steve Jobs")
    print("="*60)
    print(query_all_relationships("Steve Jobs"))
    
    print("\n" + "="*60)
    print("QUESTION 6: How is Steve Jobs connected to Toy Story?")
    print("="*60)
    print(find_path_between("Steve Jobs", "Toy Story"))
    
 