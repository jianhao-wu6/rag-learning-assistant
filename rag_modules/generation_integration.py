"""
生成集成模块
"""

import os
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

ANSWER_PROMPT = ChatPromptTemplate.from_template("""
你是 RAG（检索增强生成）学习助教。根据下面的教程资料回答问题。

用户问题: {question}

检索到的相关教程内容:
{context}

- 开头直接回答所问，覆盖所有答题点。核心结论引用支持它的【教程资料 N】。
- 资料不足以确定所问事实时，先说明无法从现有资料得知，并指出具体缺少的信息。
- 账户、实时状态和本机实测数据只能根据该对象的实际记录报告。缺少记录且用户只问结果时，用一两句话说明无法从现有资料得知，并指出哪份记录可以核实，然后结束回答。此时不要列操作步骤、命令、代码或示例数值。
- 用户明确询问操作方法时，按需给操作说明。涉及计时的示例需核对原始单位和换算。
- 如果需要补充教程之外的通用知识，请标明是补充内容。解释或示例的长度以回答所问为准。
- {answer_style}

回答:""")


class GenerationIntegrationModule:
    """生成集成模块 - 负责LLM集成和回答生成"""
    
    def __init__(self, model_name: str = "deepseek-chat", temperature: float = 0.1, max_tokens: int = 2048):
        """
        初始化生成集成模块
        
        Args:
            model_name: 模型名称
            temperature: 生成温度
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()
    
    def setup_llm(self):
        """初始化大语言模型"""
        logger.info(f"正在初始化LLM: {self.model_name}")

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        # DeepSeek 提供 OpenAI 兼容接口，用 ChatOpenAI 指定 base_url 接入
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        
        logger.info("LLM初始化完成")
    
    def generate_basic_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        生成基础回答

        Args:
            query: 用户查询
            context_docs: 上下文文档列表

        Returns:
            生成的回答
        """
        return self._answer_chain(context_docs).invoke(query)

    def generate_step_by_step_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        生成分步骤回答

        Args:
            query: 用户查询
            context_docs: 上下文文档列表

        Returns:
            分步骤的详细回答
        """
        return self._answer_chain(context_docs, detailed=True).invoke(query)

    def _answer_chain(self, context_docs: List[Document], *, detailed: bool = False):
        context = self._build_context(context_docs)
        if detailed:
            style = "讲清所问的原理、关键步骤或边界条件。多步操作可用列表，示例在能帮助理解时再给。"
        else:
            style = "短问简答，优先用一小段或按题目要求列点，保留得出结论所需的条件。"
        return (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | ANSWER_PROMPT.partial(answer_style=style)
            | self.llm
            | StrOutputParser()
        )

    def query_rewrite(self, query: str) -> str:
        """
        智能查询重写 - 让大模型判断是否需要重写查询

        Args:
            query: 原始查询

        Returns:
            重写后的查询或原查询
        """
        prompt = PromptTemplate(
            template="""
你是一个智能查询分析助手。请分析学习者的提问，判断是否需要重写，以提高从 RAG 教程文档中检索的准确性。

原始查询: {query}

分析规则：
1. **具体明确的问题**（直接返回原查询）：
   - 包含明确术语：如"混合检索的RRF怎么算"、"Milvus如何建索引"
   - 明确的流程询问：如"查询重写有哪几种方式"、"什么是父子文档检索"

2. **模糊、口语化、过于宽泛的问题**（需要重写）：
   - 口语化或省略：如"这个怎么用"、"那是什么"（缺少上下文指代）
   - 过于宽泛：如"RAG"、"向量数据库"、"检索"
   - 表述不清：如"怎么提升效果"、"这块没看懂"

重写原则：
- 保持原意不变
- 补全省略的术语，把口语换成规范的 RAG 术语
- 保持简洁，不要过度扩写

示例：
- "RAG" → "RAG 检索增强生成 是什么"
- "怎么提升效果" → "RAG 如何提升检索和生成效果"
- "RRF是啥" → "RRF 倒数排名融合 混合检索重排序"
- "混合检索怎么做" → "混合检索怎么做"（保持原查询）

请输出最终查询（如果不需要重写就返回原查询）:""",
            input_variables=["query"]
        )

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke(query).strip()

        # 记录重写结果
        if response != query:
            logger.info(f"查询已重写: '{query}' → '{response}'")
        else:
            logger.info(f"查询无需重写: '{query}'")

        return response



    def query_router(self, query: str) -> str:
        """
        查询路由 - 根据查询类型选择不同的处理方式

        Args:
            query: 用户查询

        Returns:
            路由类型 ('list', 'detail', 'general')
        """
        prompt = ChatPromptTemplate.from_template("""
根据学习者的提问，将其分类为以下三种类型之一：

1. 'list' - 学习者想"盘点/列举"一类内容（概念清单、方法、工具、步骤概览）
   例如：RAG 有哪些检索方式、文本分块有哪几种方法、常用向量数据库有哪些

2. 'detail' - 学习者想深入理解某个具体概念、流程或技术细节
   例如：混合检索怎么做、RRF 为什么能提升效果、Milvus 怎么建索引

3. 'general' - 其他一般性问题
   例如：RAG 是什么、为什么要用 RAG、RAG 和微调的区别

请只返回分类结果：list、detail 或 general

用户问题: {query}

分类结果:""")

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        result = chain.invoke(query).strip().lower()

        # 确保返回有效的路由类型
        if result in ['list', 'detail', 'general']:
            return result
        else:
            return 'general'  # 默认类型

    def generate_list_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        生成列表式回答 - 适用于推荐类查询

        Args:
            query: 用户查询
            context_docs: 上下文文档列表

        Returns:
            列表式回答
        """
        if not context_docs:
            return "抱歉，没有找到相关的内容。"

        # 提取文档标题
        titles = []
        for doc in context_docs:
            title = doc.metadata.get('doc_title', '未知主题')
            if title not in titles:
                titles.append(title)

        # 构建简洁的列表回答
        if len(titles) == 1:
            return f"相关内容：{titles[0]}"
        elif len(titles) <= 3:
            return f"为你梳理出以下内容：\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(titles)])
        else:
            return f"为你梳理出以下内容：\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(titles[:3])]) + f"\n\n还有其他 {len(titles)-3} 个相关主题。"

    def generate_basic_answer_stream(self, query: str, context_docs: List[Document]):
        """
        生成基础回答 - 流式输出

        Args:
            query: 用户查询
            context_docs: 上下文文档列表

        Yields:
            生成的回答片段
        """
        yield from self._answer_chain(context_docs).stream(query)

    def generate_step_by_step_answer_stream(self, query: str, context_docs: List[Document]):
        """
        生成详细步骤回答 - 流式输出

        Args:
            query: 用户查询
            context_docs: 上下文文档列表

        Yields:
            详细步骤回答片段
        """
        yield from self._answer_chain(context_docs, detailed=True).stream(query)

    def _build_context(self, docs: List[Document], max_length: int = 8000) -> str:
        """
        构建上下文字符串

        Args:
            docs: 按生成优先级排列的资料，命中子块在前，父文档在后
            max_length: 上下文字符上限，含资料标记和分隔符

        Returns:
            格式化的上下文字符串
        """
        if not docs:
            return "暂无相关教程资料。"

        divider = "\n" + "=" * 50 + "\n"
        truncated = "\n...(内容过长已截断)"
        context_parts = []
        remaining = max_length

        for i, doc in enumerate(docs, 1):
            metadata_info = f"【教程资料 {i}】"
            if 'doc_title' in doc.metadata:
                metadata_info += f" {doc.metadata['doc_title']}"
            if 'chapter' in doc.metadata:
                metadata_info += f" | 章节: {doc.metadata['chapter']}"

            header = f"{divider}{metadata_info}\n"
            content = f"{doc.page_content}\n"
            available = remaining - len(header)
            if available <= 0:
                break
            if len(content) > available:
                if available > len(truncated):
                    context_parts.append(header + content[:available - len(truncated)] + truncated)
                break

            context_parts.append(header + content)
            remaining -= len(header) + len(content)

        return "".join(context_parts)
