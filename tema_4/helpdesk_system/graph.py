from typing import TypedDict, Optional, Annotated, Any
from operator import add
from langchain_openai import ChatOpenAI
from rag_system import VectorRAGSystem
from config import *
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END, START
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
class HelpdeskState(TypedDict):
    consulta: str
    categoria: str #"automatica o escalada"
    respuesta_rag: Optional[str]
    confianza: float
    fuentes: list[str]
    contexto_rag: Optional[str]
    requiere_humano: bool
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
            'fuentes': resultado['fuentes'],
            'contexto_rag': resultado['respuesta'],
            'historial': [
                f"RAG ejecutado con MultiQueryRetriever",
                f"Confianza: {resultado['confianza']}",
                f"Fuentes consultadas: {len(resultado['fuentes'])}"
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
                    contexto_rag=contexto_rag,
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
            
    def preparar_escalado(self,state):
        """Preparar el escalado a un humano"""
        return {
            "requiere_humano": True,
            "historial": ['Escalado a gente humano - esperando intervención']
        }
        
    def procesar_respuesta_humano(self,state):
        """Procesa la respuesta del humano."""
        respuesta_humano = state.get('respuesta_humano',"")
        
        if respuesta_humano:
            return {
                'respuesta_final':respuesta_humano,
                'historial': ["Agente humano proporciono respuesta"]
            }
            
        return {
            'historial': ["Esperando respuesta del agente humano"]
        }
        
    def generar_respuesta_final(self,state):
        """Genera la respuesta final del sistema al ticket final del usuario"""
        
        if state.get("respuesta_final"):
            return {
                'historial': ['Respuesta final proporcionada por agente humano']
            }
        # Si no hay respuesta final: la generamos con IA(usamos la respuesta del sistema RAG)
        respuesta_rag = state.get('respuesta_rag','')
        fuentes = state.get('fuentes',[])
        
        #Enriquecer respuesta final
        respuesta_final = respuesta_rag
        if fuentes:
            fuentes_texto = ", ".join(fuentes)
            respuesta_final += f"\n\n Fuentes consultadas {fuentes_texto}"
        
        return {
            "respuesta_final": respuesta_final,
            "historial": ["Respuesta final generada automaticamente."]
        }
    
    #Funciones de enrutamiento
    def decidir_desde_clasificacion(self,state):
        """Decide hacia donde ir despues de la clasificación con contexto RAG""" 
        categoria = state.get("categoria","escalado")
        if categoria == "automatico":
            return "respuesta_final"
        else:
            return 'escalado'
    
    def decidir_desde_humano(self,state):
        """Decide si continuar o esperar respuesta humana"""
        respuesta_humano = state.get("respuesta_humano","")
        
        if respuesta_humano:
            return "procesar_humano"
        else:
            return "esperar"
    
    def crear_grafo(self):
        """Crear el grafo de langraph con los nodos y control de flujo"""
        graph = StateGraph(HelpdeskState)
        # Agregar nodos
        
        graph.add_node("rag",self.procesar_rag)
        graph.add_node('clasificar',self.clasificar_con_contexto)
        graph.add_node('escalado',self.preparar_escalado)
        graph.add_node('respuesta_final',self.generar_respuesta_final)
        graph.add_node('procesar_humano',self.procesar_respuesta_humano)
    
        #Definir la estructura del grafo
        graph.add_edge(START,'rag')
        graph.add_edge('rag','clasificar')
        
        #Edges condicionales del grafo
        graph.add_conditional_edges(
            "clasificar",
            self.decidir_desde_clasificacion,
            {
                "respuesta_final":"respuesta_final",
                "escalado": 'escalado'
            }
        )
        
        graph.add_conditional_edges(
            "escalado",
            self.decidir_desde_humano,
            {
                "procesar_humano": "procesar_humano",
                "esperar": END #Pausar la ejecución del grafo hasta que responda el humano
            }
        )
        
        graph.add_edge('procesar_humano',END)
        graph.add_edge('respuesta_final',END)
        
        self.graph = graph
        
        return graph
        
    def compilar(self):
        """Compila el grafo con checkopointer"""
        if not self.graph:
            self.crear_grafo()
            
        conn = sqlite3.connect("helpdesk.db", check_same_thread=False)
        
        checkpointer = SqliteSaver(conn)
        
        compiled = self.graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["procesar_humano"]
        )
        
        return compiled
    
def crear_helpdesk():
    helpdesk = HelpDeskGraph()
    return helpdesk.compilar()