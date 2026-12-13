import argparse
from ingestion.vector_store import KnowledgeStore
from workflows.graph import build_graph, ask

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('question')
    args = parser.parse_args()
    result = ask(build_graph(KnowledgeStore()), args.question)
    print(result['answer'])
    print('Status:', result['status'])
    print('Plan:', result.get('plan'))
    print('Validation:', result.get('validation'))
