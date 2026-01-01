import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_gpu():
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        logger.info(f"CUDA version: {torch.version.cuda}")
        device_count = torch.cuda.device_count()
        logger.info(f"Number of available GPUs: {device_count}")

        # Test GPU allocation
        try:
            x = torch.tensor([1.0, 2.0, 3.0]).cuda()
            logger.info(f"Successfully created tensor on GPU: {x.device}")

            # Get memory info
            memory_allocated = torch.cuda.memory_allocated() / 1024 ** 2
            memory_reserved = torch.cuda.memory_reserved() / 1024 ** 2
            logger.info(f"GPU Memory - Allocated: {memory_allocated:.2f}MB, Reserved: {memory_reserved:.2f}MB")

        except Exception as e:
            logger.error(f"Error testing GPU allocation: {e}")
    else:
        logger.error("CUDA is not available!")
        logger.info("Checking CUDA installation...")
        if hasattr(torch, 'cuda'):
            logger.info("PyTorch CUDA support is built")
        else:
            logger.error("PyTorch was not built with CUDA support")


if __name__ == "__main__":
    test_gpu()