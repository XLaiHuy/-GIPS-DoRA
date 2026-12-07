"""Deterministic Mock LLM Provider for offline testing, CI, and smoke validation."""

import re
from .base import BaseProvider


class MockLLMProvider(BaseProvider):
    """Offline mock provider that produces realistic Vietnamese academic counterfactual text."""

    def __init__(self, family: str = "mock", model_name: str = "mock-generator-v1"):
        super().__init__(family=family, model_name=model_name, rpm_limit=1000)

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        # Check if this is an AI Polish prompt (contains raw text block)
        if "--- ĐOẠN VĂN GỐC CẦN HIỆU ĐÍNH ---" in user_prompt:
            raw_text = (
                user_prompt.split("--- ĐOẠN VĂN GỐC CẦN HIỆU ĐÍNH ---")[1]
                .split("----------------------------------")[0]
                .strip()
            )

            if "P-LIGHT" in user_prompt:
                # Simulate light polish: fix casing, normalize technical acronyms, strictly preserve sentence count 1:1
                polished = re.sub(r"\bui\b", "UI", raw_text, flags=re.IGNORECASE)
                polished = re.sub(r"\bapi\b", "API", polished, flags=re.IGNORECASE)
                polished = re.sub(r"\bweb\b", "Web", polished, flags=re.IGNORECASE)
                polished = re.sub(r"\bcntt\b", "CNTT", polished, flags=re.IGNORECASE)
                polished = re.sub(r"\bai\b", "AI", polished, flags=re.IGNORECASE)
                polished = re.sub(r"\biot\b", "IoT", polished, flags=re.IGNORECASE)
                return polished
            elif "P-HEAVY" in user_prompt:
                # Simulate heavy polish: scholarly preamble + restructured synthesis
                return (
                    f"Từ góc độ phát triển hệ thống hiện đại, việc ứng dụng các giải pháp kiến trúc "
                    f"tiên tiến mang lại hiệu năng vượt trội và tính mở rộng cao. Cụ thể, các kết quả "
                    f"khảo sát cho thấy rằng: {raw_text} Những cải tiến này đóng vai trò then chốt "
                    f"trong việc tối ưu hóa hạ tầng triển khai phần mềm quy mô lớn."
                )
            else:  # P-medium
                # Simulate medium polish: smooth academic rewrite with transitions
                return (
                    f"Trong bối cảnh kỹ thuật hiện đại, {raw_text} Cơ chế này góp phần củng cố "
                    f"tính toàn vẹn và nâng cao năng lực vận hành của toàn bộ hệ sinh thái ứng dụng."
                )

        # Check if this is an Independent Generation (G) prompt from Skeleton
        elif "KHUNG NGỮ NGHĨA (SEMANTIC SKELETON)" in user_prompt:
            entities_match = re.search(r"bắt buộc đề cập:\s*([^\n]+)", user_prompt)
            entities_str = entities_match.group(1).strip() if entities_match else "các công nghệ trọng tâm"

            topic_match = re.search(r"Chuyên ngành:\s*([^\n]+)", user_prompt)
            topic_str = topic_match.group(1).strip() if topic_match else "Công nghệ Thông tin"

            return (
                f"Trong khuôn khổ nghiên cứu chuyên ngành {topic_str}, "
                f"việc thiết kế và hiện thực hóa các giải pháp dựa trên {entities_str} đóng vai trò "
                f"đặc biệt quan trọng. Hệ thống được xây dựng nhằm đáp ứng các yêu cầu nghiêm ngặt "
                f"về hiệu năng tính toán, độ trễ xử lý và khả năng thích ứng linh hoạt trong môi trường "
                f"phân tán. Thông qua quá trình thực nghiệm và kiểm thử đa diện, các mô hình thành phần "
                f"đã chứng minh được tính ổn định và hiệu quả vượt trội, mở ra hướng ứng dụng thực tiễn "
                f"bền vững cho các bài toán khoa học dữ liệu và kỹ thuật phần mềm."
            )

        # Fallback generic academic response
        return (
            "Nghiên cứu này đề xuất một giải pháp tổng thể nhằm giải quyết triệt để bài toán kỹ thuật đặt ra. "
            "Các kết quả đánh giá thực nghiệm cho thấy phương pháp đạt được hiệu năng cao và độ chính xác vượt trội."
        )
