class _R:
    def register(self, *a, **k):
        def d(x): return x
        return d
ARCH_REGISTRY=_R()
