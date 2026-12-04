from typing import TypedDict, Optional, Annotated, Any
from operator import add
from langchain_openai import ChatOpenAI
from rag_system import VectorRAGSystem
from config import *
from langchain_core.prompts import ChatPromptTemplate
class HelpDeskState(TypeDict):
    consulta: str
    categoria: str #"automatica o escalada"
    respuesta_rag: Optional[str]
    confianza: float
    fuentes: list[str]
    contexto_rag: Optional[str]
    require_humano: bool
    respuesta_humano: Optional[str]
    respuesta_final: Optional[str]
    historial:Annotated[list[str],add]
    
class HelpDeskGraph:
    """Grafo del sistema HelpDesk"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model='gpt-4o-mini',temperature=0.1)
        self.rag = VectorRAGSystem(chroma_path=CHROMADB_PATH)
        self.graph = None
        
    def procesar_rag(self,state):
        """Busca el contexto de la consulta itilizando el sistema RAG"""
        consulta = state['consulta']
        resultado = self.rag.buscar(consulta)
        return {
            'respuesta_rag': resultado['respuesta'],
            'confianza': resultado['confianza'],
            'fuentes': resultado['contexto'],
            'contexto_rag': resultado['respuesta'],
            'historial': [
                f"RAG ejecutado con MultiQueryRetriever",
                f"Confianza: {resultado['confianza']}",
                f"Fuentes consultadas"
            ]
        }
    
    def clasificar_con_contexto(self,state):
        """Clasifica la consulta para responder automaticamente o escalar con el contexto del RAG"""
        consulta = state['consulta']
        contexto_rag = state.get('contexto_rag','')
        confianza = state.get('confianza',0)
        
        prompt = ChatPromptTemplate.from_template(
            """Analiza este consulta de helpdesk y decide si se puede responder automaticamente o si necesita escalado
            
            CONSULTA DEL USUARIO {consulta}

            INFORMACION ENCONTRADA EN LA BASE DE CONOCIMIENTO:
            {contexto_rag}
            
            CONFIANZA EN LA BÚSQUEDA: {confianza}

            Criterios de decisión: 
            - AUTOMATICO: Si la información de la BD responde completamente la consulta,
            tiene buena confianza(>0.6, y es un tema estándar/procedimiento conocido)
            
            - ESCALADO: Si la información es insuficiente, confianza baja, problema complejo/único,
            requiere acceso a sistemas internos, o involucra decisiones de negocio
            
            Responde solo con "automatico" o "escalado" y una breve justificación (máximo 20 palabras):"""
        )
    
            try:
                response = self.llm.invoke(prompt.format(
                    consulta =consulta,
                    contexto=contexto_rag,
                    confianza = confianza
                ))
                
                content = response.content.strip().lower()
                
                if "automatico" in content or "automático" in content:
                    categoria = "automatico"
                elif "escalado" in content:
                    categoria = 'escalado'
                else:
                    categoria = 'automatico' if confianza >= 0.60 else 'escalado'
                
                return {
                    'categoria':categoria,
                    "historial": [
                        f"Clasificación con contexto: {categoria}",
                        f"Justificación: {response.content}"
                    ]
                }
            
            except Exception as e:
                categoria = 'automatico' if confianza >= 0.60 else 'escalado'
                return {
                    'categoria': categoria,
                    'historial':[f'Error en la clasificación usando confianza {confianza}']
                }