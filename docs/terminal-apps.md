# Full-screen terminal apps

`ai-congress ask` covers most terminal use. These two add menus, a model picker and scrolling transcripts. Both are clients of `ai-congress serve`.

## Go

```bash
cd gotui && go build -o ai-congress-tui ./cmd/ai-congress-tui
./ai-congress-tui --server http://localhost:8000
./ai-congress-tui --start-service      # or let it start the server from this checkout
```

It also runs without a screen: `--ask "..." --mode deliberation`, `--list-models`, `--list-triads` and `--health` print and exit, and `--json` makes them machine-readable. `ACCESSIBLE=1` replaces the full-screen interface with one plain prompt at a time.

## Rust

```bash
cd tui-rs && cargo run --release -- --server http://localhost:8000
```

`Space` seats a model, `Enter` continues, `Ctrl+S` changes the mode, `Tab` changes the layout, and `F1` lists the keys of the current screen. It also shows the congressional simulation, where the members of a chamber debate and amend a bill:

```bash
cargo run --release -- --simulation --topic "Should AI systems be regulated by federal law?" --agents 5 --ticks 50
```
