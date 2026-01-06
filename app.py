from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np

# Import the XAI engine
from xai_engine import BreastCancerExplainer

# Initialize FastAPI app
app = FastAPI(
    title="Breast Cancer XAI API",
    description="API for breast cancer prediction with explainable AI (SHAP & Integrated Gradients)",
    version="1.0.0"
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the explainer once at startup (cached singleton)
explainer = None

@app.on_event("startup")
async def load_model():
    """Load model and explainer on startup to avoid loading on each request"""
    global explainer
    print("Loading model and initializing explainer...")
    explainer = BreastCancerExplainer()
    print("Model loaded successfully!")


# Request/Response Models
class PredictionRequest(BaseModel):
    """Input features for prediction (12 features, already scaled)"""
    features: List[float]
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": [0.5, -0.3, 0.8, -0.2, 0.1, -0.5, 0.6, -0.4, 0.3, -0.1, 0.7, -0.6]
            }
        }


class FeatureImportance(BaseModel):
    feature: str
    importance: float
    direction: str


class PredictionResponse(BaseModel):
    prediction: float
    diagnosis: str
    confidence: float
    shap_features: List[FeatureImportance]
    ig_features: List[FeatureImportance]


class DetailedExplanationResponse(BaseModel):
    prediction: float
    diagnosis: str
    confidence: float
    shap_top_features: List[FeatureImportance]
    ig_top_features: List[FeatureImportance]
    all_shap_values: List[float]
    all_ig_values: List[float]


# API Endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Breast Cancer XAI API is running"}


@app.get("/features")
async def get_feature_names():
    """Get the list of feature names expected by the model"""
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"features": explainer.top_features, "count": len(explainer.top_features)}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Get prediction with SHAP-based explanation.
    
    - **features**: List of 12 scaled feature values
    - Returns: Prediction probability, diagnosis, and top 3 important features
    """
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    if len(request.features) != 12:
        raise HTTPException(
            status_code=400, 
            detail=f"Expected 12 features, got {len(request.features)}"
        )
    
    try:
        data = np.array(request.features)
        result = explainer.explain_prediction_api(data)
        
        return PredictionResponse(
            prediction=result["prediction"],
            diagnosis=result["diagnosis"],
            confidence=result["confidence"],
            shap_features=[FeatureImportance(**f) for f in result["shap_features"]],
            ig_features=[FeatureImportance(**f) for f in result["ig_features"]]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=DetailedExplanationResponse)
async def explain(request: PredictionRequest):
    """
    Get detailed explanation with both SHAP and Integrated Gradients.
    
    - **features**: List of 12 scaled feature values
    - Returns: Full SHAP values, IG values, and top features from both methods
    """
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    if len(request.features) != 12:
        raise HTTPException(
            status_code=400, 
            detail=f"Expected 12 features, got {len(request.features)}"
        )
    
    try:
        data = np.array(request.features)
        prediction, shap_values, ig_values, shap_features, ig_features = explainer.explain_prediction(data)
        
        pred_val = float(prediction[0][0])
        confidence = pred_val if pred_val > 0.5 else 1 - pred_val
        
        return DetailedExplanationResponse(
            prediction=pred_val,
            diagnosis="Malignant" if pred_val > 0.5 else "Benign",
            confidence=round(confidence, 4),
            shap_top_features=[
                FeatureImportance(
                    feature=name,
                    importance=float(val),
                    direction="increases risk" if val > 0 else "decreases risk"
                )
                for name, val in shap_features
            ],
            ig_top_features=[
                FeatureImportance(
                    feature=name,
                    importance=float(val),
                    direction="increases risk" if val > 0 else "decreases risk"
                )
                for name, val in ig_features
            ],
            all_shap_values=[float(v) for v in shap_values.flatten()],
            all_ig_values=[float(v) for v in ig_values.numpy().flatten()]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run with: uvicorn app:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
