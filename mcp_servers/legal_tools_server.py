from mcp.server.fastmcp import FastMCP


mcp = FastMCP("legal-tools")


@mcp.tool()
def classify_legal_question(question: str) -> dict:
    """识别法律问题类型。"""
    if any(word in question for word in ("工资", "离职", "劳动", "公司辞退")):
        category = "劳动纠纷"
    elif any(word in question for word in ("租房", "房东", "房租", "押金")):
        category = "租赁纠纷"
    elif any(word in question for word in ("结婚", "离婚", "抚养", "继承")):
        category = "婚姻家事"
    elif any(
        word in question
        for word in (
            "合同", "违约", "欠款", "欠钱", "欠我", "借钱", "借款", "借给",
            "还钱", "要债", "债务", "债权",
        )
    ):
        category = "合同纠纷"
    else:
        category = "一般法律咨询"
    return {"category": category, "question": question}


@mcp.tool()
def generate_legal_risk_checklist(category: str) -> dict:
    """根据法律问题类型生成证据、时效、管辖和行动提示。"""
    common = [
        "保留合同、聊天记录、转账记录等原始证据",
        "确认争议发生时间，注意诉讼或仲裁时效",
    ]
    specific = {
        "劳动纠纷": ["准备劳动合同、工资流水和考勤记录", "确认是否应先申请劳动仲裁"],
        "合同纠纷": ["核对违约责任、解除条款和付款节点", "整理违约事实与损失依据"],
        "租赁纠纷": ["保存租赁合同、押金凭证和交接照片", "核对退租及押金扣除依据"],
        "婚姻家事": ["整理身份、财产和亲属关系证明", "涉及未成年人时优先考虑其权益"],
    }
    items = common + specific.get(
        category,
        ["补充所在城市、金额、时间线和已有材料", "必要时咨询执业律师"],
    )
    return {"category": category, "risk_checklist": items}


if __name__ == "__main__":
    mcp.run(transport="stdio")
