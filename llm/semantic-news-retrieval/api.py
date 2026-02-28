"""
FastAPI web interface for the news retrieval system.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn
from config.settings import Settings
from retrieval.retriever import NewsRetriever


# Initialize FastAPI app
app = FastAPI(
    title="News Retrieval System",
    description="A news article retrieval system using Google Gemini embeddings and ChromaDB",
    version="1.0.0"
)

# Global retriever instance
retriever: Optional[NewsRetriever] = None


class SearchRequest(BaseModel):
    """Request model for search queries."""
    query: str
    k: Optional[int] = 5
    with_scores: Optional[bool] = False


class SearchResult(BaseModel):
    """Response model for search results."""
    headline: str
    url: str
    category: str
    content_preview: str
    similarity_score: Optional[float] = None


class SearchResponse(BaseModel):
    """Response model for search API."""
    query: str
    results: List[SearchResult]
    total_results: int


@app.on_event("startup")
async def startup_event():
    """Initialize the retriever on startup."""
    global retriever
    try:
        settings = Settings()
        retriever = NewsRetriever(settings)
        retriever.build_vector_store()
        print("News retrieval system initialized successfully")
    except Exception as e:
        print(f"Failed to initialize retrieval system: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "News Retrieval System API",
        "version": "1.0.0",
        "endpoints": {
            "search": "/search",
            "stats": "/stats",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    
    return {"status": "healthy", "retriever_ready": True}


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    
    return retriever.get_stats()


@app.post("/search", response_model=SearchResponse)
async def search_news(request: SearchRequest):
    """Search for news articles."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")
    
    try:
        # Perform search
        results = retriever.search(
            query=request.query,
            k=request.k,
            with_scores=request.with_scores
        )
        
        # Format results
        formatted_results = []
        for doc in results:
            result = SearchResult(
                headline=doc.metadata.get('headline', 'N/A'),
                url=doc.metadata.get('url', 'N/A'),
                category=doc.metadata.get('category_unclean', 'N/A'),
                content_preview=doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                similarity_score=doc.metadata.get('similarity_score') if request.with_scores else None
            )
            formatted_results.append(result)
        
        return SearchResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


if __name__ == "__main__":
    # Load settings to get API configuration
    settings = Settings()
    api_config = settings.get_config_section('api')
    
    uvicorn.run(
        app, 
        host=api_config.get('host', '0.0.0.0'), 
        port=api_config.get('port', 8000),
        reload=api_config.get('reload', False)
    )