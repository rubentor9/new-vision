Visão Noturna IA — Guia rápido
Data: 2025-08-10

Conteúdo:
- index.html
- style.css
- app.js
- README.txt (este ficheiro)

Como correr no PC (localhost):
1) Extrai esta pasta.
2) Abre um terminal na pasta e corre um servidor local:
   - Python 3:
     python -m http.server 8000
   - ou VS Code → extensão "Live Server" → Go Live.
3) Abre no browser: http://localhost:8000
4) Carrega em "Iniciar câmara" e aceita a permissão.

Como testar no iPhone:
- iOS só permite câmara em HTTPS ou localhost.
Opções:
A) Publicar em HTTPS (CodePen/Netlify/GitHub Pages) e abrir o link no Safari.
B) Usar um túnel HTTPS (ex.: ngrok) apontado para o teu localhost.

Uso recomendado:
- Deixa "Auto", "Estabilizar" e "Anti-flicker" ON.
- Modo ecrã: começa em "Ecrã (pro)"; se não fechar o retângulo, muda para "Ecrã (Hough)".
- Ajustes finos: CannyLo/Hi, Área%, AR min/max.

Notas:
- O desempenho depende do modelo do iPhone. Mantém o aparelho fresco.
- Se o FPS cair, reduz a luz ambiente do ecrã alvo (fundo claro) e aproxima.
- COCO-SSD é pesado; usa apenas quando precisares de pessoa/objetos.

Qualquer dúvida, manda print/erro e eu afino os parâmetros por ti.
