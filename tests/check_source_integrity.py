"""Check local import targets and decoder call signatures without GPU imports."""
import ast
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    trees = {}
    for path in (root / 'StaticWorldEngine').rglob('*.py'):
        parts = path.relative_to(root).with_suffix('').parts
        module = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        trees[module] = ast.parse(path.read_text(encoding='utf-8'))
    checked = 0
    for module, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = node.module or ''
            if node.level:
                base = module.split('.')[:-node.level]
                target = '.'.join(base + target.split('.'))
            if not target.startswith('StaticWorldEngine'):
                continue
            assert target in trees, f'Missing internal module: {target}'
            exports = {
                n.name for n in trees[target].body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            for alias in node.names:
                assert alias.name in exports or target + '.' + alias.name in trees, f'Missing internal symbol: {target}.{alias.name}'
                checked += 1
    runner = next(n for n in trees['StaticWorldEngine.engine.runner'].body
                  if isinstance(n, ast.ClassDef) and n.name == 'StaticStreamRunner')
    decoder = next(n for n in trees['StaticWorldEngine.kernels.lightweight_vae'].body
                   if isinstance(n, ast.ClassDef) and n.name == 'StreamingLightTAEDecoder')
    signatures = {}
    for cls in (runner, decoder):
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        signatures[cls.name] = {a.arg for a in init.args.args + init.args.kwonlyargs}
    calls = 0
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in signatures:
                for keyword in node.keywords:
                    if keyword.arg:
                        assert keyword.arg in signatures[node.func.id], f'Unknown argument: {keyword.arg}'
                calls += 1
    print(f'PASS: all package syntax, {checked} internal imported symbols, {calls} runner/decoder call signatures')


if __name__ == '__main__':
    main()
