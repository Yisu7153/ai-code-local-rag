"""项目自定义异常与退出码。"""

from __future__ import annotations


class RAGError(Exception):
    """所有领域异常的基类。"""

    exit_code = 1
    error_type = "internal"
    default_message = "发生未预期的错误"

    def __init__(self, message: str = "") -> None:
        self.message = message or self.default_message
        super().__init__(self.message)


class ConfigError(RAGError):
    """配置缺失或取值非法。"""

    exit_code = 3
    error_type = "config"
    default_message = "配置无效"


class DocumentError(RAGError):
    """文档批次无法处理。"""

    exit_code = 4
    error_type = "document"
    default_message = "文档处理失败"


class EmbeddingError(RAGError):
    """向量模型下载、加载或编码失败。"""

    exit_code = 5
    error_type = "embedding"
    default_message = "向量化失败"


class VectorStoreError(RAGError):
    """索引缺失、损坏或与当前配置不一致。"""

    exit_code = 6
    error_type = "vector_store"
    default_message = "向量索引错误"


class LLMError(RAGError):
    """调用大模型失败。"""

    exit_code = 7
    error_type = "llm"
    default_message = "调用大模型失败"


class LLMAuthError(LLMError):
    error_type = "llm_auth"
    default_message = "API 密钥无效或没有权限"


class LLMQuotaError(LLMError):
    error_type = "llm_quota"
    default_message = "账户额度不足"


class LLMModelNotFoundError(LLMError):
    error_type = "llm_model_not_found"
    default_message = "模型或接口地址不存在"


class LLMTimeoutError(LLMError):
    error_type = "llm_timeout"
    default_message = "调用大模型超时"


class LLMConnectionError(LLMError):
    error_type = "llm_connection"
    default_message = "无法连接大模型服务"
