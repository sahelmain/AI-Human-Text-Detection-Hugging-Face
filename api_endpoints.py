"""
API endpoints for programmatic access to AI text detection.
"""
import json
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from text_pipeline import predict, CLASSICAL_MODELS, NEURAL_MODELS
from pathlib import Path

@dataclass
class PredictionRequest:
    """Data class for prediction requests."""
    text: str
    model_name: Optional[str] = "CNN"
    include_confidence: bool = True
    include_explanation: bool = False

@dataclass
class PredictionResponse:
    """Data class for prediction responses."""
    prediction: str
    confidence: float
    model_used: str
    processing_time: float
    text_length: int
    timestamp: float
    explanation: Optional[str] = None

class APIEndpoints:
    """
    API-like endpoints for the Streamlit app.
    """
    
    def __init__(self, model_loader, security_manager, analytics_manager, *, models=None):
        # Only a fully loaded bundle can reproduce the Streamlit predictions.
        self.models = models or {}
        self.model_loader = model_loader
        self.security_manager = security_manager
        self.analytics_manager = analytics_manager
    
    def predict_text(self, request: PredictionRequest, user_id: str) -> Dict[str, Any]:
        """
        Main prediction endpoint.
        
        Args:
            request: Prediction request data
            user_id: User identifier
            
        Returns:
            Prediction response
        """
        start_time = time.time()
        
        try:
            # Security validation
            if not self.security_manager.check_rate_limit(user_id, "prediction"):
                return {
                    "error": "Rate limit exceeded",
                    "code": 429,
                    "message": "Too many requests. Please try again later."
                }
            
            # Input validation
            is_valid, sanitized_text = self.security_manager.validate_and_sanitize_input(request.text)
            if not is_valid:
                return {
                    "error": "Invalid input",
                    "code": 400,
                    "message": sanitized_text
                }
            
            name = (request.model_name or "cnn").lower()
            if name not in NEURAL_MODELS | CLASSICAL_MODELS:
                return {"success": False, "error": "Unknown classifier", "code": 400}
            try:
                label, _, confidence = predict(sanitized_text, name, self.models)
            except KeyError:
                return {
                    "success": False,
                    "error": "Model bundle unavailable",
                    "code": 503,
                    "message": "Pass the loaded Streamlit models bundle to APIEndpoints.",
                }
            except ValueError as exc:
                return {"success": False, "error": str(exc), "code": 400}
            prediction_result = {
                "prediction": "AI" if label == 1 else "Human",
                "confidence": confidence,
            }

            processing_time = time.time() - start_time
            
            # Track analytics
            self.analytics_manager.track_prediction(
                user_id=user_id,
                model_name=request.model_name,
                prediction=prediction_result["prediction"],
                confidence=prediction_result["confidence"],
                text_length=len(sanitized_text),
                processing_time=processing_time
            )
            
            # Build response
            response = {
                "prediction": prediction_result["prediction"],
                "confidence": prediction_result["confidence"],
                "model_used": request.model_name,
                "processing_time": processing_time,
                "text_length": len(sanitized_text),
                "timestamp": time.time()
            }
            
            if request.include_explanation:
                response["explanation"] = self._generate_explanation(
                    sanitized_text, 
                    prediction_result
                )
            
            return {"success": True, "data": response}
            
        except Exception as e:
            self.analytics_manager.track_error(
                error_type="prediction_error",
                error_message=str(e),
                user_id=user_id,
                model_name=request.model_name
            )
            
            return {
                "error": "Internal server error",
                "code": 500,
                "message": "An error occurred while processing your request"
            }
    
    def batch_predict(self, texts: List[str], model_name: str, user_id: str) -> Dict[str, Any]:
        """
        Batch prediction endpoint.
        
        Args:
            texts: List of texts to analyze
            model_name: Name of the model to use
            user_id: User identifier
            
        Returns:
            Batch prediction response
        """
        # Check rate limits for batch processing
        if not self.security_manager.check_rate_limit(user_id, "batch_prediction"):
            return {
                "error": "Rate limit exceeded",
                "code": 429,
                "message": "Batch processing rate limit exceeded"
            }
        
        if len(texts) > 100:  # Limit batch size
            return {
                "error": "Batch too large",
                "code": 400,
                "message": "Maximum 100 texts per batch"
            }
        
        results = []
        errors = []
        
        for i, text in enumerate(texts):
            try:
                request = PredictionRequest(text=text, model_name=model_name)
                result = self.predict_text(request, user_id)
                
                if result.get("success"):
                    results.append({"index": i, "result": result["data"]})
                else:
                    errors.append({"index": i, "error": result})
                    
            except Exception as e:
                errors.append({"index": i, "error": str(e)})
        
        return {
            "success": bool(results),
            "data": {
                "results": results,
                "errors": errors,
                "total_processed": len(results),
                "total_errors": len(errors)
            }
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about available models.
        
        Returns:
            Model information
        """
        available = self.available_models()
        return {
            "success": True,
            "data": {
                "available_models": available,
                "default_model": "cnn" if "cnn" in available else None,
            },
        }

    def available_models(self):
        """Return classifiers with the preprocessing assets required by predict."""
        available = []
        if "vectorizer" in self.models:
            available.extend(CLASSICAL_MODELS.intersection(self.models))
        if "vocab_to_idx" in self.models:
            available.extend(NEURAL_MODELS.intersection(self.models))
        return sorted(available)

    def get_analytics(self, user_id: str) -> Dict[str, Any]:
        """
        Get analytics data (admin only).
        
        Args:
            user_id: User identifier
            
        Returns:
            Analytics data
        """
        # Simple admin check (in real implementation, would be more sophisticated)
        if not self._is_admin_user(user_id):
            return {
                "error": "Unauthorized",
                "code": 403,
                "message": "Admin access required"
            }
        
        analytics_data = self.analytics_manager.get_dashboard_metrics()
        
        return {
            "success": True,
            "data": analytics_data
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Health check endpoint.
        
        Returns:
            Health status
        """
        available = self.available_models()
        return {
            "success": bool(available),
            "data": {
                "status": "available" if available else "unavailable",
                "timestamp": time.time(),
                "models": available,
            },
        }

    def _generate_explanation(self, text, prediction_result):
        label = prediction_result["prediction"]
        score = prediction_result["confidence"]
        return f"{label} received a model score of {score:.1%}. This does not prove authorship."

    def _is_admin_user(self, user_id: str) -> bool:
        """Check if user has admin privileges."""
        # Simple implementation - in production, would check against user database
        return user_id == "admin" or user_id.startswith("admin_")

# Helper functions for Streamlit integration
def create_api_interface():
    """Create API interface in Streamlit sidebar."""
    import streamlit as st
    with st.sidebar.expander("🔌 API Access", expanded=False):
        st.markdown("### Programmatic Access")
        st.markdown("This app provides API-like endpoints for programmatic access:")
        
        endpoints = [
            "**predict_text()** - Single text prediction",
            "**batch_predict()** - Batch text processing", 
            "**get_model_info()** - Model information",
            "**health_check()** - System health status"
        ]
        
        for endpoint in endpoints:
            st.markdown(f"• {endpoint}")
        
        st.markdown("---")
        st.markdown("💡 **Usage Example:**")
        st.code("""
# In the app, pass the loaded bundle to APIEndpoints(..., models=models).
request = PredictionRequest(
    text="Your text here",
    model_name="CNN",
    include_explanation=True
)
result = api.predict_text(request, user_id)
        """, language="python")
