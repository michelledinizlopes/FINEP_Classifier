#!/bin/bash

# --- CONFIGURAÇÕES ---
PYTHON_SCRIPT="run_multi.py"
LOG_FILE="python_app.log"
PID_FILE="python_app.pid"
PYTHON_EXE="poetry run python"

MLFLOW_PID_FILE="mlflow.pid"
MLFLOW_LOG_FILE="mlflow.log"
MLFLOW_HOST="127.0.0.1"
MLFLOW_PORT="5000"

# --- PROGRESSO ---
# Os valores de progresso (TOTAL_RUNS, OUTPUTS_DIR, OUTPUTS_PREFIX) são extraídos
# dinamicamente de run_multi.py por grid_info(). Não edite-os aqui: a única fonte
# de verdade é o run_multi.py.

# -------------------------------------------------------
# Treinamento
# -------------------------------------------------------

start() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "ERRO: O processo já está rodando (PID: $PID)."
            exit 1
        else
            echo "Aviso: Arquivo de PID encontrado, mas processo não ativo. Limpando..."
            rm "$PID_FILE"
        fi
    fi

    echo "Iniciando $PYTHON_SCRIPT..."
    nohup $PYTHON_EXE "$PYTHON_SCRIPT" > "$LOG_FILE" 2>&1 &
    NEW_PID=$!
    echo $NEW_PID > "$PID_FILE"
    echo "Sucesso: Processo iniciado com PID $NEW_PID."
    echo "Logs: tail -f $LOG_FILE"
}

stop() {
    if [ ! -f "$PID_FILE" ]; then
        echo "ERRO: Arquivo de PID não existe. Processo provavelmente não está rodando."
        exit 1
    fi

    PID=$(cat "$PID_FILE")
    echo "Parando processo $PID..."
    kill "$PID"
    sleep 2
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "Processo não parou com SIGTERM. Forçando com SIGKILL..."
        kill -9 "$PID"
    fi
    rm "$PID_FILE"
    echo "Processo parado."
}

# Extrai TOTAL_RUNS, OUTPUTS_DIR e OUTPUTS_PREFIX direto de run_multi.py via parse AST
# (sem executar o treino). Imprime pares KEY=VALUE shell-evaláveis. Sai != 0 em falha.
grid_info() {
    poetry run python - "$PYTHON_SCRIPT" <<'PY'
import ast, os, sys

path = sys.argv[1]
try:
    with open(path) as f:
        tree = ast.parse(f.read())
except Exception as e:
    print(f"grid_info: falha ao ler/parsear {path}: {e}", file=sys.stderr)
    sys.exit(1)

# Mapa de atribuições de nível de módulo: nome -> nó de valor.
assigns = {}
for node in tree.body:
    if isinstance(node, ast.Assign):
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                assigns[tgt.id] = node.value

# 1) TOTAL_RUNS = produto dos len() dos args de product(...) no for.
grid_names = None
for node in ast.walk(tree):
    if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
        fn = node.iter.func
        fname = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
        if fname == "product":
            grid_names = [a.id for a in node.iter.args if isinstance(a, ast.Name)]
            break

if not grid_names:
    print("grid_info: product(...) não encontrado no for de run_multi.py", file=sys.stderr)
    sys.exit(1)

safe_globals = {"__builtins__": {}}
safe_locals = {"range": range}
total = 1
for name in grid_names:
    if name not in assigns:
        print(f"grid_info: variável de grid '{name}' sem atribuição de módulo", file=sys.stderr)
        sys.exit(1)
    try:
        value = eval(ast.unparse(assigns[name]), safe_globals, safe_locals)
        total *= len(value)
    except Exception as e:
        print(f"grid_info: falha ao avaliar '{name}': {e}", file=sys.stderr)
        sys.exit(1)

# 2) OUTPUTS_DIR / OUTPUTS_PREFIX a partir da f-string do path de output.
def leading_const(js):
    # Primeira parte constante de uma JoinedStr, se houver.
    if js.values and isinstance(js.values[0], ast.Constant) and isinstance(js.values[0].value, str):
        return js.values[0].value
    return None

out_const = None
# Preferência: f-string com FormattedValue referenciando o contador 'i'.
for node in ast.walk(tree):
    if isinstance(node, ast.JoinedStr):
        has_i = any(
            isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.value.id == "i"
            for v in node.values
        )
        c = leading_const(node)
        if has_i and c and "/" in c:
            out_const = c
            break
# Fallback: primeira f-string cuja constante inicial contém '/'.
if out_const is None:
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            c = leading_const(node)
            if c and "/" in c:
                out_const = c
                break

if out_const is None:
    print("grid_info: path de output (f-string) não encontrado em run_multi.py", file=sys.stderr)
    sys.exit(1)

out_const = out_const.rstrip("/")
outputs_dir = os.path.dirname(out_const)
outputs_prefix = os.path.basename(out_const)

print(f"TOTAL_RUNS={total}")
print(f"OUTPUTS_DIR={outputs_dir}")
print(f"OUTPUTS_PREFIX={outputs_prefix}")
PY
}

progress() {
    # Carrega TOTAL_RUNS, OUTPUTS_DIR, OUTPUTS_PREFIX direto de run_multi.py.
    INFO=$(grid_info)
    if [ $? -ne 0 ] || [ -z "$INFO" ]; then
        echo "Progresso: indisponível (não foi possível ler $PYTHON_SCRIPT)."
        return 1
    fi
    eval "$INFO"

    if [ -z "$TOTAL_RUNS" ] || [ -z "$OUTPUTS_DIR" ]; then
        echo "Progresso: indisponível (dados incompletos de $PYTHON_SCRIPT)."
        return 1
    fi

    # Conta diretórios outputs{i} já criados como proxy de runs concluídas.
    DONE=0
    if [ -d "$OUTPUTS_DIR" ]; then
        DONE=$(find "$OUTPUTS_DIR" -maxdepth 1 -type d -name "${OUTPUTS_PREFIX}*" 2>/dev/null | wc -l)
        DONE=$(echo "$DONE" | tr -d ' ')
    fi

    if [ "$TOTAL_RUNS" -gt 0 ] 2>/dev/null; then
        PCT=$(awk "BEGIN { printf \"%.1f\", ($DONE / $TOTAL_RUNS) * 100 }")
    else
        PCT="?"
    fi
    echo "Progresso: $DONE / $TOTAL_RUNS runs (${PCT}%)."
    echo "Nota: a run em andamento já cria a pasta, então pode contar como concluída."
}

status() {
    if [ ! -f "$PID_FILE" ]; then
        echo "Status: Processo NÃO está rodando (nenhum PID encontrado)."
    else
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "Status: Processo ESTÁ rodando (PID: $PID)."
        else
            echo "Status: Processo NÃO está rodando (PID obsoleto)."
        fi
    fi
    progress
}

# -------------------------------------------------------
# MLflow UI
# -------------------------------------------------------

mlflow_start() {
    if [ -f "$MLFLOW_PID_FILE" ]; then
        PID=$(cat "$MLFLOW_PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "ERRO: MLflow já está rodando (PID: $PID)."
            exit 1
        else
            echo "Aviso: Arquivo de PID do MLflow encontrado, mas processo não ativo. Limpando..."
            rm "$MLFLOW_PID_FILE"
        fi
    fi

    echo "Iniciando MLflow UI em http://$MLFLOW_HOST:$MLFLOW_PORT ..."
    nohup poetry run mlflow ui --host "$MLFLOW_HOST" --port "$MLFLOW_PORT" > "$MLFLOW_LOG_FILE" 2>&1 &
    NEW_PID=$!
    echo $NEW_PID > "$MLFLOW_PID_FILE"
    echo "Sucesso: MLflow iniciado com PID $NEW_PID."
    echo "Acesse: http://$MLFLOW_HOST:$MLFLOW_PORT"
    echo "Nota: Dados atualizam ao recarregar a página no navegador (F5)."
    echo "Logs: tail -f $MLFLOW_LOG_FILE"
}

mlflow_stop() {
    if [ ! -f "$MLFLOW_PID_FILE" ]; then
        echo "ERRO: Arquivo de PID do MLflow não existe. Serviço provavelmente não está rodando."
        return 1
    fi

    PID=$(cat "$MLFLOW_PID_FILE")
    echo "Parando MLflow (PID: $PID)..."
    kill "$PID"
    sleep 2
    if ps -p "$PID" > /dev/null 2>&1; then
        echo "Processo não parou com SIGTERM. Forçando com SIGKILL..."
        kill -9 "$PID"
    fi
    rm "$MLFLOW_PID_FILE"
    echo "MLflow parado."
}

mlflow_status() {
    if [ ! -f "$MLFLOW_PID_FILE" ]; then
        echo "MLflow Status: NÃO está rodando (nenhum PID encontrado)."
    else
        PID=$(cat "$MLFLOW_PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            echo "MLflow Status: ESTÁ rodando (PID: $PID) — http://$MLFLOW_HOST:$MLFLOW_PORT"
        else
            echo "MLflow Status: NÃO está rodando (PID obsoleto)."
        fi
    fi
}

mlflow_restart() {
    echo "Reiniciando MLflow..."
    if [ -f "$MLFLOW_PID_FILE" ]; then
        mlflow_stop
        sleep 1
    else
        echo "MLflow não estava rodando. Iniciando..."
    fi
    mlflow_start
}

# -------------------------------------------------------
# Dispatch
# -------------------------------------------------------

case "$1" in
    start)           start ;;
    stop)            stop ;;
    status)          status ;;
    grid-info)       grid_info ;;
    mlflow-start)    mlflow_start ;;
    mlflow-stop)     mlflow_stop ;;
    mlflow-status)   mlflow_status ;;
    mlflow-restart)  mlflow_restart ;;
    *)
        echo "Uso: $0 {COMANDO}"
        echo ""
        echo "  Treinamento (run_multi.py):"
        echo "    start             Inicia o treinamento em background"
        echo "    stop              Para o treinamento"
        echo "    status            Verifica se o treinamento está rodando + progresso (% de runs)"
        echo "    grid-info         Mostra TOTAL_RUNS/OUTPUTS_DIR extraídos de $PYTHON_SCRIPT"
        echo ""
        echo "  MLflow UI (http://$MLFLOW_HOST:$MLFLOW_PORT):"
        echo "    mlflow-start      Inicia o MLflow UI"
        echo "    mlflow-stop       Para o MLflow UI"
        echo "    mlflow-status     Verifica se o MLflow UI está rodando"
        echo "    mlflow-restart    Reinicia o MLflow UI"
        echo ""
        echo "  Nota MLflow: dados atualizam ao recarregar a página (F5)."
        echo "               Logs: tail -f $MLFLOW_LOG_FILE"
        ;;
esac

