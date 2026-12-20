# SpeechScribe

Gravação e transcrição de voz ao vivo para `.txt`, `.wav` e `.json`, com interface desktop em PySide6 e modelo Whisper.

## Recursos

- Gravação ao vivo com transcrição simultânea (provisório e definitivo)
- Formas de onda e medidor de nível em tempo real
- Salvamento automático de `.txt`, `.wav` e `.json` com carimbo de data/hora
- Tela de configurações (microfone, modelo Whisper, idioma, pasta de saída, precisão, threads, beam size)
- Logs em arquivo e console
- Auto-atualização via GitHub Releases
- Builds multiplataforma:
  - Linux: AppImage, `.deb`, `.rpm`
  - macOS: `.app`, `.dmg`
  - Windows: `.exe`

## Provedor de transcrição: local ou remoto

A captura de áudio é a mesma nos dois modos; só muda quem transcreve:

- **Local** (padrão): faster-whisper nesta máquina — modelos/dispositivo/precisão em `settings.json` (`model`, `whisper_device`, `whisper_compute`, `whisper_threads`, `whisper_beam`).
- **Remoto**: cada trecho fechado pelo VAD é enviado à API central (Vox, compatível com a SDK OpenAI) no desktop com GPU, acessível pela Tailscale. No MVP remoto **não há parciais** — só o texto confirmado de cada trecho, com indicador “transcrevendo (remoto)…”. **Não há fallback silencioso**: se o servidor estiver fora, o app avisa e não grava transcrição (o `.wav` continua sendo salvo; trechos que falharam são contados em `falhas_transcricao` no JSON).

Configuração (precedência: CLI > ambiente > `settings.json`):

| Campo | Env | Default |
|---|---|---|
| `transcription_provider` | `TRANSCRIPTION_PROVIDER` | `local` |
| `remote_api_url` | `TRANSCRIPTION_API_URL` | — (ex.: `http://desktop:8000/v1`) |
| `remote_model` | `TRANSCRIPTION_MODEL` | `whisper-large-v3-turbo` |
| `remote_timeout_s` | `TRANSCRIPTION_TIMEOUT_S` | `120` |
| *(só ambiente, nunca salvo)* | `TRANSCRIPTION_API_KEY` | — |

```bash
export TRANSCRIPTION_PROVIDER=remote
export TRANSCRIPTION_API_URL=http://desktop:8000/v1   # MagicDNS Tailscale ou IP 100.x
export TRANSCRIPTION_API_KEY=<chave do Vox>
uv run -m speechscribe
# ou tudo pela CLI:
uv run -m speechscribe --provider remote --remote-url http://desktop:8000/v1 --remote-model whisper-large-v3-turbo
```

Na UI: o indicador no topo mostra `Local · <modelo> · <device>` ou `Remoto · <modelo> · <URL>` (nunca a chave); **Configurações** troca o provedor sem reiniciar (botão **Testar conexão** verifica só `/health`); no remoto o combo de modelo local fica desabilitado. Streaming é MVP2 do servidor e ainda não é usado pelo cliente.

## Requisitos

- Python 3.9+
- PySide6
- faster-whisper
- numpy
- sounddevice
- requests

## Instalação (desenvolvimento)

```bash
git clone https://github.com/seu-usuario/speechscribe.git
cd speechscribe

uv sync
uv run -m speechscribe
```

Para adicionar uma nova dependência:

```bash
uv add <pacote>
```

Para rodar os testes:

```bash
uv sync --extra dev
uv run pytest tests/
```

## Build executável

```bash
unset VIRTUAL_ENV
uv run pyinstaller build/speechscribe.spec
```

Os artefatos ficam em `dist/`.

Os modelos Whisper **não são empacotados** no instalador (seriam centenas de MBs a vários GBs). Eles são baixados automaticamente do Hugging Face na primeira execução do app, de acordo com o modelo selecionado nas configurações.

## CI/CD

A cada push na branch `main`, o GitHub Actions gera releases para Linux, macOS e Windows.

## Licença

MIT
