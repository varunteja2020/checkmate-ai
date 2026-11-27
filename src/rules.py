def reconcile_transaction(vision_data: dict, pos_data: dict) -> dict:
    pos_items = pos_data.get("items", [])
    pos_qty = sum(item["qty"] for item in pos_items)
    pos_names = [item["name"].lower() for item in pos_items]
    pos_total = sum(item["qty"] * item["unit_price"] for item in pos_items)

    vis_qty = vision_data.get("visual_qty", 0)
    vis_names = [name.lower() for name in vision_data.get("detected_items", [])]

    if vis_qty > pos_qty:
        return {
            "status": "MISMATCH_SCAN_SKIP",
            "rule_triggered": "RULE_01_QTY_MISMATCH",
            "shopper_nudge": f"Friendly check: Camera spotted {vis_qty} items, but {pos_qty} was scanned. Did you miss one?",
            "attendant_alert": f"Scan-skip: {vis_qty} physical items vs {pos_qty} scanned.",
            "exposure_usd": round((vis_qty - pos_qty) * 1.50, 2),
        }

    matched = any(any(p in v or v in p for p in pos_names) for v in vis_names)
    if not matched and vis_qty > 0:
        return {
            "status": "MISMATCH_SUBSTITUTION",
            "rule_triggered": "RULE_02_ITEM_SWAP",
            "shopper_nudge": f"Quick check: Camera saw {', '.join(vision_data['detected_items'])}, but receipt shows {', '.join(i['name'] for i in pos_items)}.",
            "attendant_alert": f"Item swap: Visual={vision_data['detected_items']} vs POS={pos_names}",
            "exposure_usd": round(max(0.0, 5.99 - pos_total), 2),
        }

    return {
        "status": "VERIFIED_MATCH",
        "rule_triggered": "RULE_00_PASS",
        "shopper_nudge": "All items verified. Thank you for shopping!",
        "attendant_alert": None,
        "exposure_usd": 0.0,
    }
