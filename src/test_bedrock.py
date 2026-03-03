import boto3
from llama_index.llms.bedrock_converse import BedrockConverse

# Initialize the Bedrock Runtime client
client = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

# Use the ID you found!
llm = BedrockConverse(
    model="us.anthropic.claude-sonnet-4-6", 
    client=client
)

print("🚀 Launching SIMBA Shield Probe (Claude 4.6)...")

try:
    response = llm.complete("Confirm identity and system status.")
    print(f"\n--- SUCCESS ---\n{response}")
except Exception as e:
    print(f"\n--- FAILURE ---\nError: {e}")