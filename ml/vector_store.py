import chromadb


def get_client() -> chromadb.ClientAPI:
    """ChromaDB Cloud client; used by both ml.train (indexing) and ml.model (search)."""
    # In production, prefer reading these from environment variables
    return chromadb.CloudClient(
        api_key="put your api key here",
        tenant="put your tenant id here",
        database="put your database name here",
    )


def get_collection(name: str = "products"):
    """Get or create a collection by name; app uses 'find_the_fit' for embeddings."""
    client = get_client()
    return client.get_or_create_collection(name)

