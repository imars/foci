from openai import OpenAI
from swarm import Swarm, Agent
import os
import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

os.environ['OPENAI_BASE_URL'] = config['inference']['base_url']
os.environ['OPENAI_API_KEY'] = config['inference']['api_key']

ollama_client = OpenAI(
    base_url=config['inference']['base_url'],
    api_key=config['inference']['api_key']
)

class FociBackendAdapter:
    def __init__(self):
        self.swarm = Swarm(client=ollama_client)
        self.model = config['inference']['model']

    def run_agent(self, agent, messages, context_vars=None):
        return self.swarm.run(
            agent=agent,
            messages=messages,
            context_variables=context_vars or {},
            model_override=self.model
        )