// Check for required environment variables with fallback defaults for testing
const OPENAI_API_KEY = process.env.OPENAI_API_KEY || "sk-test-key-for-local-testing";

const QDRANT_URL = process.env.QDRANT_URL || "http://localhost:6333";

const COLLECTION_NAME = process.env.QDRANT_COLLECTION_NAME || "test-collection";

const QDRANT_API_KEY = process.env.QDRANT_API_KEY;
// Note: QDRANT_API_KEY is optional, so we don't check if it exists

export { OPENAI_API_KEY, QDRANT_URL, COLLECTION_NAME, QDRANT_API_KEY };