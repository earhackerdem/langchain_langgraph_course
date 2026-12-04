from typing import TypedDict, Optional, Annotated, Any
from operator import add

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