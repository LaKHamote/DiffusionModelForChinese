"""Símbolos do domínio combinado SWPC-SWWC."""

from src.swwc.symbols import (
    SUPPORTED_OPERATORS as SWWC_OPERATORS,
    LEX_OPERATOR,
)

from src.swpc.symbols import (
    BINARY_LAYOUTS,
    TERNARY_LAYOUTS,
    VARIADIC_LAYOUTS,
)

# Operador que agrupa os caracteres de um mesmo morfema.
MSEQ_OPERATOR = "MSEQ"

# MSEQ representa uma sequência na ordem original.
MSEQ_DIRECTION = "/"

# Marcador final da sequência de treinamento.
END_TOKEN = "END"

# Operadores internos dos caracteres.
SWPC_OPERATORS = (
    *BINARY_LAYOUTS,
    *TERNARY_LAYOUTS,
    *VARIADIC_LAYOUTS,
)

# Operadores aceitos na representação combinada.
COMBINED_OPERATORS = (
    *SWWC_OPERATORS,
    *SWPC_OPERATORS,
    MSEQ_OPERATOR,
)

# Símbolos compartilhados pelas duas gramáticas.
DIRECTION_MARKERS = ("/", "‡")
OPEN = "<"
CLOSE = ">"
SEPARATOR = ","

# Envoltório especial do SWWC.
OPEN_LEX = "["
CLOSE_LEX = "]"

# Verificação preventiva de conflitos entre operadores.
_collisions = (
    set(SWWC_OPERATORS) & set(SWPC_OPERATORS)
)

if _collisions:
    raise ValueError(
        f"Operadores SWWC/SWPC em conflito: {_collisions}"
    )

if MSEQ_OPERATOR in (
    set(SWWC_OPERATORS) | set(SWPC_OPERATORS)
):
    raise ValueError(
        "MSEQ já existe em um dos domínios originais."
    )
