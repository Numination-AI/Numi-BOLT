# Tokenizer

Tokenizador inicial de Numi-BOLT en C++20. Esta versión mínima separa texto por espacios, normaliza a minúsculas en ASCII y convierte palabras conocidas a IDs. Las palabras desconocidas reciben `unknown_id`.

No es todavía Unigram ni una implementación multilingüe completa. Se ampliará después con subpalabras, entrenamiento de vocabulario y normalización Unicode.