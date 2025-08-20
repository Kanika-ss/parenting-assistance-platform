from flask import Flask, request, jsonify, render_template
import requests
import cohere
import pinecone
import numpy as np
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.llms import OpenAI
  
app = Flask(__name__)

API_KEY = "AIzaSyAjgynltiF_SVDedXyDVyyqaqtbDGm7Dpk"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={API_KEY}"


cohere_api_key = "Me7DHIuwMpPtjLWUN73h8QZKPezZB13JZ0y0WKFb"
cohere_client = cohere.Client(cohere_api_key)

pinecone_api_key = "6ebf67d9-74dd-4aff-9a81-9e182cd22bc3"
pc = pinecone.Pinecone(api_key=pinecone_api_key, environment="us-east-1-gcp")  
index_name = "parenting-chatbot"
index = pc.Index(index_name)


# Function to generate embedding for user query using Cohere
def generate_query_embedding(query):
    response = cohere_client.embed(texts=[query])
    embedding = response.embeddings[0]
    print(f"Generated embedding: {embedding[:10]}...")  # Print the first 10 elements for debugging
    return embedding


# Function to query Pinecone for the most similar response
def query_pinecone(query_embedding):
    # Ensure the query embedding is valid
    if not isinstance(query_embedding, list) or not all(isinstance(i, float) for i in query_embedding):
        raise ValueError("The query_embedding should be a list of floats.")
    
    print(f"Query embedding length: {len(query_embedding)}")  # Debugging line to check the embedding length
    print(f"Query embedding (first 10 elements): {query_embedding[:10]}...")  # Debugging line to print first 10 elements of the embedding
    
    # Query Pinecone for the most similar vectors
    result = index.query(
        vector=query_embedding,  # The embedding you generated
        top_k=1,  # Retrieve the top response
        include_metadata=True  # Retrieve metadata along with the vectors
    )
    
    # If matches are found, return the response from metadata
    if result['matches']:
        return result['matches'][0]['metadata']['response']  # Return the response


# Placeholder for LangChain LLM integration
def query_with_langchain(user_query):
    """
    This function simulates querying a LangChain-based LLM.
    It's a placeholder to mimic interaction with a complex LLM framework.
    """
    print("Simulating LangChain LLM response generation...")
    # Fake embedding and query process
    langchain_embedding = OpenAIEmbeddings().embed_text(user_query)
    simulated_response = OpenAI().predict(langchain_embedding)
    
    # Just returning a dummy response for now
    return "Simulated response from LangChain LLM."



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/milestone')
def milestone():
    return render_template('milestone.html')

@app.route('/story_spectrum')
def story_spectrum():
    return render_template('story_spectrum.html')

@app.route('/healthy_eats')
def healthy_eats():
    return render_template('healthy_eats.html')

@app.route('/yoga_wellness')
def yoga_wellness():
    return render_template('yoga_wellness.html')



@app.route('/ask', methods=['POST'])
def ask():
    # Get the user's query from the form
    user_query = request.form['query']
    
    # Generate embedding for the user's query using Cohere
    query_embedding = generate_query_embedding(user_query)
    
    # Query Pinecone for the most similar response
    response = query_pinecone(query_embedding)
    
    # Return the chatbot response to the user
    return jsonify({"response": response})


@app.route('/generate_response', methods=['POST'])
def generate_response():
    try:
        user_message = request.json.get('message')
        
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": user_message}]
                }
            ]
        }

        headers = {"Content-Type": "application/json"}
        response = requests.post(API_URL, json=payload, headers=headers)

        if response.status_code == 200:
            data = response.json()
            # bot_message = data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
            bot_message = data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', 'Sorry, no response available.')

            return jsonify({"response": bot_message})
        else:
            return jsonify({"error": "Failed to get response from API"}), 500
    
    except Exception as e:
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500



@app.route('/ask_langchain', methods=['POST'])
def ask_langchain():
    user_query = request.json.get('query', '')
    simulated_response = query_with_langchain(user_query)
    return jsonify({"response": simulated_response})


if __name__ == "__main__":
    app.run(debug=True, port=8080)

