# Tipos de memoria principales con LangGraph

La gestión inteligente de memoria es fundamental para crear agentes conversacionales efectivos. Mientras que la memoria básica y la ventana deslizante cubren casos fundamentales, existen estrategias más sofisticadas que pueden transformar significativamente la experiencia del usuario. En este artículo exploraremos las técnicas de gestión de memoria más importantes que puedes implementar en LangGraph, con ejemplos para OpenAI (ChatGPT), Google (Gemini) y Anthropic (Claude).

## Qué cambió en LangGraph

Antes de los ejemplos, conviene conocer cuatro detalles de la versión actual (LangGraph 1.x):

- **Los mensajes se acumulan.** Si el campo `messages` usa el reducer `add_messages`, devolver una lista desde un nodo **añade** mensajes en lugar de reemplazarlos. Para reemplazar o borrar el historial usamos `RemoveMessage` con `REMOVE_ALL_MESSAGES` (ver `replace_messages` más abajo).
- **`MemorySaver` es ahora `InMemorySaver`.** El nombre antiguo sigue funcionando como alias, pero el nuevo es el recomendado.
- **El contenido de un mensaje puede ser una lista de bloques.** Claude y Gemini suelen devolver `content` como lista (texto, razonamiento, etc.). Por eso usamos `msg.text` en lugar de `msg.content`.
- **`trim_messages` ya cuenta tokens.** No hace falta una función propia de estimación para recortar por tokens.

## El Problema de la Memoria Ilimitada

Antes de explorar las soluciones, es crucial entender por qué necesitamos estrategias de gestión de memoria:

- **Limitaciones de contexto:** Los LLMs tienen ventanas de contexto finitas.
- **Costos crecientes:** Más tokens significan mayor costo por llamada.
- **Degradación de rendimiento:** Contextos muy largos pueden distraer al modelo.
- **Latencia:** Procesar historiales extensos aumenta el tiempo de respuesta.

## Base común: estado y helpers

Todos los ejemplos comparten el mismo estado y un helper para reemplazar el historial:

```python
from typing import Annotated
from langgraph.graph import MessagesState
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain_core.messages import (
    AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, trim_messages
)

class ChatState(MessagesState):
    # MessagesState ya define: messages: Annotated[list[AnyMessage], add_messages]
    conversation_summary: str

def replace_messages(new_messages: list[AnyMessage]) -> list:
    """add_messages solo añade; para reemplazar el historial, borramos todo y reinsertamos."""
    return [RemoveMessage(id=REMOVE_ALL_MESSAGES), *new_messages]
```

### Modelos de los ejemplos

Cada ejemplo recibe un modelo creado con `get_llm`. Así el mismo código funciona con ChatGPT, Gemini o Claude:

```python
from langchain_openai import ChatOpenAI                     # pip install langchain-openai
from langchain_google_genai import ChatGoogleGenerativeAI   # pip install langchain-google-genai
from langchain_anthropic import ChatAnthropic               # pip install langchain-anthropic

def get_llm(proveedor: str = "openai"):
    if proveedor == "openai":
        return ChatOpenAI(model="gpt-5.6-luna", temperature=0)
    if proveedor == "gemini":
        return ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
    if proveedor == "claude":
        return ChatAnthropic(model="claude-haiku-5-5", temperature=0)
    raise ValueError(f"Proveedor desconocido: {proveedor}")
```

> **Nota:** los nombres de modelo cambian con frecuencia. Confirma el modelo vigente en la documentación de cada proveedor antes de usarlo. El curso usa `gpt-4o-mini` en sus archivos de ejemplo.

## Estrategias de Gestión de Memoria

### 1. Memoria de Resumen (Summarization Memory)

Esta estrategia condensa automáticamente conversaciones largas en resúmenes concisos, preservando el contexto esencial mientras mantiene el historial manejable.

**Cuándo usar:** Conversaciones largas donde el contexto histórico es importante pero no necesitas cada detalle.

```python
def should_summarize(state: ChatState) -> str:
    """Decide si necesitamos resumir la conversación"""
    return "summarize" if len(state["messages"]) >= 10 else "chatbot"

def summarize_conversation(state: ChatState, llm) -> dict:
    """Condensa los mensajes antiguos en un resumen y conserva los 4 más recientes"""
    messages = state["messages"]
    recientes = messages[-4:]
    antiguos = messages[:-4]

    texto = "\n".join(f"{m.type}: {m.text}" for m in antiguos)
    prompt = (
        f"Resumen anterior: {state.get('conversation_summary', '')}\n\n"
        f"Nuevos mensajes a resumir:\n{texto}\n\n"
        "Crea un resumen conciso que capture los puntos clave de la conversación."
    )
    nuevo_resumen = llm.invoke(prompt).text

    return {
        "messages": replace_messages(recientes),
        "conversation_summary": nuevo_resumen,
    }
```

El resumen no se guarda como mensaje: se inyecta como mensaje de sistema en el nodo del chatbot (ver el [ejemplo completo](#ejemplo-completo-con-los-tres-proveedores)).

### 2. Memoria de Filtrado Inteligente

En lugar de eliminar mensajes por antigüedad, esta estrategia mantiene los mensajes más relevantes o importantes según criterios específicos.

**Cuándo usar:** Cuando algunos mensajes son más valiosos que otros (decisiones importantes, preferencias del usuario, etc.).

```python
def es_importante(msg: AnyMessage) -> bool:
    if isinstance(msg, SystemMessage):
        return True  # Siempre mantener system messages
    texto = msg.text.lower()
    return (
        any(palabra in texto for palabra in ("importante", "recuerda", "preferencia"))
        or len(texto) > 200  # Mensajes largos pueden ser importantes
    )

def filter_important_messages(state: ChatState) -> dict:
    """Mantiene los mensajes importantes y los 4 más recientes, en orden cronológico"""
    messages = state["messages"]
    if len(messages) <= 8:
        return {}  # No necesita filtrado aún

    n = len(messages)
    indices = {i for i, m in enumerate(messages) if es_importante(m)}
    indices.update(range(max(n - 4, 0), n))  # Los 4 más recientes siempre se conservan

    conservados = [messages[i] for i in sorted(indices)]
    return {"messages": replace_messages(conservados)}
```

### 3. Memoria por Límite de Tokens

Gestiona la memoria basándose en el conteo de tokens, proporcionando control preciso sobre el uso del contexto. `trim_messages` hace el trabajo: recorta desde el final y respeta el mensaje de sistema.

**Cuándo usar:** Cuando necesitas optimización precisa de costos o trabajas cerca de límites de contexto específicos.

```python
def manage_memory_by_tokens(state: ChatState, max_tokens: int = 2000) -> dict:
    """Recorta el historial para que quepa en max_tokens"""
    messages = state["messages"]
    recortados = trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",            # Conservar lo más reciente
        token_counter="approximate",  # Aproximación rápida; también acepta un modelo
        start_on="human",           # El historial empieza en un mensaje del usuario
        include_system=True,        # Conservar el mensaje de sistema
    )
    if len(recortados) == len(messages):
        return {}  # No hay nada que recortar
    return {"messages": replace_messages(recortados)}

def check_token_limit(state: ChatState, max_tokens: int = 2000) -> str:
    """Decide si hace falta recortar"""
    recortados = trim_messages(
        state["messages"], max_tokens=max_tokens, strategy="last",
        token_counter="approximate", start_on="human", include_system=True,
    )
    return "manage_tokens" if len(recortados) < len(state["messages"]) else "chatbot"
```

### 4. Memoria Híbrida por Tipo de Mensaje

Aplica diferentes estrategias de retención según el tipo de mensaje, optimizando para diferentes patrones de uso.

**Cuándo usar:** En agentes que manejan diferentes tipos de interacciones (comandos, chat casual, tareas específicas).

```python
def hybrid_memory_management(state: ChatState) -> dict:
    """Retiene según el tipo de mensaje: todos los de sistema, 4 del usuario y 2 de la IA"""
    messages = state["messages"]
    if len(messages) <= 6:
        return {}

    sistema = [i for i, m in enumerate(messages) if isinstance(m, SystemMessage)]
    usuario = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    ia = [i for i, m in enumerate(messages) if isinstance(m, AIMessage)]

    # Índices a conservar; sorted() mantiene el orden cronológico original
    # (los ToolMessage se descartan: cuidado si tu agente usa herramientas)
    conservar = sorted(set(sistema) | set(usuario[-4:]) | set(ia[-2:]))
    return {"messages": replace_messages([messages[i] for i in conservar])}
```

### 5. Memoria con Ventana Deslizante Adaptativa

Extiende la ventana deslizante básica con lógica adaptativa que ajusta el tamaño de la ventana según el contexto.

**Cuándo usar:** Cuando la importancia del contexto varía según el tipo de conversación o tarea.

```python
def calculate_adaptive_window_size(messages: list[AnyMessage]) -> int:
    """Calcula el tamaño de la ventana según lo que aparece en la conversación"""
    base_size = 6

    if any("código" in m.text.lower() for m in messages[-3:]):
        return base_size + 4  # Más contexto para programación

    if any("historia" in m.text.lower() for m in messages[-2:]):
        return base_size + 6  # Más contexto para narrativas

    if any(len(m.text) > 500 for m in messages[-2:]):
        return base_size - 2  # Menos mensajes si son muy largos

    return base_size

def adaptive_sliding_window(state: ChatState) -> dict:
    """Ventana deslizante que se adapta al contexto"""
    messages = state["messages"]
    window_size = calculate_adaptive_window_size(messages)
    if len(messages) <= window_size:
        return {}
    return {"messages": replace_messages(messages[-window_size:])}
```

### 6. Memoria con Prioridad de Contexto

Mantiene mensajes basándose en su relevancia para la conversación actual, usando análisis semántico simple.

**Cuándo usar:** Conversaciones que saltan entre temas pero donde el contexto temático es crucial.

```python
def priority_context_memory(state: ChatState) -> dict:
    """Conserva los 8 mensajes más relevantes para el contexto actual"""
    messages = state["messages"]
    if len(messages) <= 8:
        return {}

    recent_content = " ".join(m.text for m in messages[-3:])
    keywords = extract_keywords(recent_content)

    n = len(messages)
    puntuados = []
    for i, msg in enumerate(messages):
        relevancia = calculate_relevance(msg.text, keywords)
        bonus_reciente = (i + 1) / n * 0.1  # Los mensajes más recientes tienen más bonus
        puntuados.append((relevancia + bonus_reciente, i))

    top = sorted(puntuados, reverse=True)[:8]
    indices = sorted(i for _, i in top)  # Reordenar cronológicamente
    return {"messages": replace_messages([messages[i] for i in indices])}

def extract_keywords(text: str) -> list[str]:
    """Extrae palabras clave simples del texto"""
    # Implementación simple: en producción usarías NLP o embeddings
    stop_words = {"el", "la", "de", "que", "y", "en", "un", "es", "se", "no", "te", "lo"}
    palabras = [p for p in text.lower().split() if len(p) > 3 and p not in stop_words]
    return list(dict.fromkeys(palabras))[:10]  # Hasta 10 palabras únicas, en orden de aparición

def calculate_relevance(text: str, keywords: list[str]) -> float:
    """Calcula relevancia simple basada en palabras clave"""
    texto = text.lower()
    coincidencias = sum(1 for k in keywords if k in texto)
    return coincidencias / max(len(keywords), 1)
```

## Ejemplo completo con los tres proveedores

Este grafo une la memoria de resumen con un checkpointer. Cambiando el argumento de `get_llm` usas ChatGPT, Gemini o Claude sin tocar el resto:

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

def build_app(llm):
    def chatbot(state: ChatState) -> dict:
        system = [SystemMessage(content="Eres un asistente amigable que recuerda conversaciones previas.")]
        if state.get("conversation_summary"):
            system.append(SystemMessage(content=f"Resumen previo: {state['conversation_summary']}"))
        respuesta = llm.invoke(system + state["messages"])
        return {"messages": [respuesta]}

    grafo = StateGraph(ChatState)
    grafo.add_node("summarize", lambda s: summarize_conversation(s, llm))
    grafo.add_node("chatbot", chatbot)
    grafo.add_conditional_edges(START, should_summarize, {"summarize": "summarize", "chatbot": "chatbot"})
    grafo.add_edge("summarize", "chatbot")
    grafo.add_edge("chatbot", END)
    return grafo.compile(checkpointer=InMemorySaver())

# Mismo hilo (thread_id) = misma conversación
for proveedor in ["openai", "gemini", "claude"]:
    app = build_app(get_llm(proveedor))
    config = {"configurable": {"thread_id": f"demo-{proveedor}"}}
    resultado = app.invoke({"messages": [HumanMessage(content="Hola, soy Saúl. Recuerda que prefiero Python.")]}, config)
    print(proveedor, "->", resultado["messages"][-1].text)
```

## Nuevas estrategias a considerar

Las seis estrategias anteriores trabajan solo con el historial de la conversación actual. Estas otras amplían el alcance:

- **Memoria a largo plazo (store):** guarda hechos entre sesiones con `InMemoryStore` (o un store persistente) organizados por usuario, por ejemplo `("usuarios", user_id)`. Es la base de agentes que "recuerdan" al usuario días después.
- **Memoria semántica o de perfil:** un LLM extrae hechos estructurados ("prefiere Python", "trabaja en salud") y los guarda como un perfil que se inyecta en cada turno. Es más compacto que el historial completo.
- **Recuperación por embeddings:** en lugar de palabras clave, busca en el historial los mensajes semánticamente más parecidos a la pregunta actual. Mejora mucho la estrategia 6.
- **Checkpointer persistente:** `InMemorySaver` pierde el estado al reiniciar el proceso. Para producción usa un checkpointer con base de datos, como SQLite (`SqliteSaver`, paquete `langgraph-checkpoint-sqlite`) o Postgres (`PostgresSaver`, paquete `langgraph-checkpoint-postgres`).
- **Resumen con middleware:** en agentes de LangChain 1.x, `SummarizationMiddleware` automatiza la estrategia 1 con disparadores por tokens o por número de mensajes.
- **Poda de resultados de herramientas:** las salidas de herramientas suelen ser lo más voluminoso del historial. Reemplazarlas por un resumen corto suele ahorrar más tokens que recortar mensajes de texto.

## Mejores Prácticas

- **Empieza Simple:** Comienza con ventana deslizante y evoluciona según necesidades.
- **Mide el Impacto:** Monitorea tokens usados, costos y calidad de respuestas.
- **Ajusta Dinámicamente:** Permite configuración de parámetros basada en feedback.
- **Mantén Transparencia:** Informa al usuario cuando se pierde contexto.
- **Testa Exhaustivamente:** Diferentes estrategias funcionan mejor para diferentes casos.
- **Usa `msg.text`:** Así tu código funciona igual con ChatGPT, Gemini y Claude.

## Conclusión

La gestión efectiva de memoria en LangGraph va mucho más allá de simplemente mantener los últimos N mensajes. Las estrategias avanzadas como memoria de resumen, filtrado inteligente y ventanas adaptativas pueden transformar dramáticamente la experiencia del usuario, permitiendo conversaciones más largas, contextualizadas y costo-eficientes.

La clave está en entender tu caso de uso específico y elegir la combinación correcta de estrategias. Experimenta con diferentes enfoques, mide su impacto en la calidad de las respuestas y optimiza según los patrones de uso reales de tus usuarios.

En los próximos videos del curso veremos cómo implementar algunas de estas estrategias paso a paso, incluyendo la integración con LLMs para operaciones como resumir y analizar relevancia de contexto.
