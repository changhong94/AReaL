from areal.engine.vllm_ext.vllm_worker_extension import VLLMWorkerExtension

class SokobanWorker(VLLMWorkerExtension):
    def publish_sokoban(self, path, version):
        import torch
        from safetensors import safe_open
        runner = self.model_runner
        if version <= getattr(self, "_sokoban_version", -1):
            raise RuntimeError("Out-of-order publication")
        params = dict(runner.model.named_parameters())
        with safe_open(path, framework="pt", device="cpu") as weights, torch.no_grad():
            if set(weights.keys()) != set(params):
                raise RuntimeError(f"Runtime weight set mismatch: {set(weights.keys()) ^ set(params)}")
            runner._adaptive_memory.mark_dirty(("weights",))
            for name, param in params.items():
                source = weights.get_tensor(name)
                if source.shape != param.shape or source.dtype != param.dtype:
                    raise RuntimeError(f"Runtime parameter mismatch {name}")
                param.copy_(source)
        torch.npu.synchronize()
        self._sokoban_version = version
        return {"version": version, "parameters": len(params)}
