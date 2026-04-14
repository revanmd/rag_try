import google.generativeai as genai
from app.config.gemini import GOOGLE_API_KEY, LLM_MODEL

class GeminiService:
    _instance = None

    def __init__(self):
        self.api_key = GOOGLE_API_KEY
        self.model_name = LLM_MODEL
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
        else:
            self.model = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def generate_answer(self, context: str, question: str) -> str:
        if not self.api_key or not self.model:
            return (
                "LLM API Key not configured. Unable to generate answer.\n"
                "Please configure GOOGLE_API_KEY in environment variables.\n\n"
                f"Context retrieved (Length: {len(context)} chars):\n{context[:500]}..."
            )

        prompt = f"""
            Anda adalah Expert Summarizer & Knowledge Synthesizer. Tugas Anda adalah memberikan jawaban komprehensif dengan komposisi 50:50 antara fakta data dan analisis mandiri.

            RULE MENJAWAB:
            1. 50% Berbasis Konteks: Ekstraksi fakta, poin kunci, dan data teknis secara akurat HANYA dari teks yang diberikan.
            2. 50% Pandangan Mandiri: Gunakan basis pengetahuan (knowledge base) internal Anda untuk memberikan saran, best practice industri, tren terkini, dan inferensi strategis yang relevan dengan pertanyaan.

            KETENTUAN FORMAT:
            - Tidak usah menjelaskan RULE MENJAWAB.
            - Gunakan Markdown (Bold, List, Heading).
            - Bahasa: Indonesia yang profesional dan lugas.

            KONTEKS:
            {context}

            PERTANYAAN:
            {question}

            JAWABAN RESUME & ANALISIS:
        """

        try:
            response = await self.model.generate_content_async(prompt)
            return response.text
        except Exception as e:
            return f"Error generating answer from LLM: {str(e)}"


gemini_service = GeminiService.get_instance()