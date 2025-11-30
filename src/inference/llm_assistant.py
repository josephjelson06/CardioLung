"""
LLM integration for disease information and recommendations
Uses Groq API (free tier available)
"""

import os
from typing import Dict, Optional
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import config
from src.utils.file_utils import setup_logger

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False


logger = setup_logger('llm_assistant')


class LLMAssistant:
    """LLM Assistant for providing medical information and recommendations"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize LLM Assistant
        
        Args:
            api_key: Groq API key (optional, will use env variable if not provided)
        """
        self.api_key = api_key or config.GROQ_API_KEY
        self.client = None
        
        if not GROQ_AVAILABLE:
            logger.warning("Groq library not installed. Install with: pip install groq")
            return
        
        if not self.api_key:
            logger.warning(
                "No Groq API key found. Please set GROQ_API_KEY environment variable "
                "or provide it during initialization. Get a free API key from: "
                "https://console.groq.com/keys"
            )
            return
        
        try:
            self.client = Groq(api_key=self.api_key)
            logger.info("LLM Assistant initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing Groq client: {str(e)}")
    
    def is_available(self) -> bool:
        """Check if LLM is available for use"""
        return GROQ_AVAILABLE and self.client is not None
    
    def get_disease_explanation(
        self,
        disease_name: str,
        disease_info: Dict,
        model_type: str
    ) -> str:
        """
        Get detailed explanation about the disease
        
        Args:
            disease_name: Name of the detected condition
            disease_info: Disease information from config
            model_type: 'cardio' or 'lung'
            
        Returns:
            Detailed explanation from LLM
        """
        if not self.is_available():
            return self._get_fallback_explanation(disease_info)
        
        organ_type = "heart" if model_type == "cardio" else "lung/respiratory"
        
        prompt = f"""You are a medical assistant helping patients understand their {organ_type} health screening results.

The patient's audio analysis has detected: {disease_name}

Here's the basic information about this condition:
- Description: {disease_info.get('description', 'N/A')}
- Severity: {disease_info.get('severity', 'N/A')}

Please provide:
1. A clear, patient-friendly explanation of what this condition means
2. What might cause this condition
3. Common symptoms to watch for
4. Why early detection is important

Keep the explanation compassionate, clear, and around 150-200 words. Avoid medical jargon where possible, and remind the patient that this is a screening tool and they should consult a healthcare professional for proper diagnosis.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a compassionate medical assistant helping patients understand health screening results. Provide clear, accurate, and reassuring information."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error getting LLM response: {str(e)}")
            return self._get_fallback_explanation(disease_info)
    
    def get_recommendations(
        self,
        disease_name: str,
        disease_info: Dict,
        model_type: str
    ) -> str:
        """
        Get personalized recommendations
        
        Args:
            disease_name: Name of the detected condition
            disease_info: Disease information from config
            model_type: 'cardio' or 'lung'
            
        Returns:
            Recommendations from LLM
        """
        if not self.is_available():
            return self._get_fallback_recommendations(disease_info)
        
        organ_type = "heart" if model_type == "cardio" else "lung/respiratory"
        
        prompt = f"""You are a medical assistant providing health recommendations.

A patient's {organ_type} sound analysis detected: {disease_name}

Basic recommendations from our database:
{chr(10).join('- ' + rec for rec in disease_info.get('recommendations', []))}

When to see a doctor: {disease_info.get('when_to_see_doctor', 'Consult healthcare provider')}

Please provide:
1. Lifestyle modifications that may help
2. Self-care tips and monitoring advice
3. Red flags or warning signs that require immediate medical attention
4. Encouragement and positive steps they can take

Keep it actionable, specific, and around 150-200 words. Emphasize the importance of professional medical consultation.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful medical assistant providing health recommendations. Be specific, actionable, and emphasize professional medical care."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error getting LLM response: {str(e)}")
            return self._get_fallback_recommendations(disease_info)
    
    def chat(self, user_message: str, context: Dict) -> str:
        """
        General chat function for Q&A
        
        Args:
            user_message: User's question
            context: Context about the diagnosis (disease_name, disease_info, model_type)
            
        Returns:
            LLM response
        """
        if not self.is_available():
            return ("I'm currently unavailable. Please consult the disease information "
                   "provided or speak with a healthcare professional.")
        
        disease_name = context.get('disease_name', 'Unknown')
        model_type = context.get('model_type', 'unknown')
        organ_type = "heart" if model_type == "cardio" else "lung/respiratory"
        
        system_prompt = f"""You are a medical assistant helping a patient who received results from a {organ_type} sound screening.
        
Their screening detected: {disease_name}

Answer their questions clearly and compassionately. If asked about:
- Symptoms: Describe what they might experience
- Treatment: Give general information but emphasize seeing a doctor for specific treatment
- Prognosis: Be honest but hopeful, and stress importance of professional care
- Prevention: Provide practical lifestyle advice

Always remind them that this is a screening tool and they should consult healthcare professionals for diagnosis and treatment.
Keep responses concise (100-150 words) unless more detail is specifically requested.
"""
        
        try:
            response = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_message
                    }
                ],
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error in chat: {str(e)}")
            return "I'm having trouble responding right now. Please consult a healthcare professional for your questions."
    
    def _get_fallback_explanation(self, disease_info: Dict) -> str:
        """Fallback explanation when LLM is unavailable"""
        return f"""**About this condition:**

{disease_info.get('description', 'Information about this condition.')}

**Severity Level:** {disease_info.get('severity', 'Please consult a doctor')}

**Important Note:** This is an AI screening tool. For accurate diagnosis and treatment, please consult a qualified healthcare professional.
"""
    
    def _get_fallback_recommendations(self, disease_info: Dict) -> str:
        """Fallback recommendations when LLM is unavailable"""
        recs = disease_info.get('recommendations', [])
        recs_text = '\n'.join(f"• {rec}" for rec in recs)
        
        when_to_see = disease_info.get('when_to_see_doctor', 'Consult your doctor')
        
        return f"""**Recommendations:**

{recs_text}

**When to see a doctor:**
{when_to_see}

**Remember:** These are general recommendations. Always consult with a healthcare professional for personalized medical advice and treatment.
"""


# Singleton instance
_llm_assistant = None


def get_llm_assistant(api_key: Optional[str] = None) -> LLMAssistant:
    """Get or create LLM assistant instance"""
    global _llm_assistant
    if _llm_assistant is None:
        _llm_assistant = LLMAssistant(api_key=api_key)
    return _llm_assistant
