DOCS = {
    "refund":   "Refunds are available within 30 days of purchase if the item is unused.",
    "digital":  "Digital products such as e-books cannot be refunded once downloaded.",
    "timeline": "Refunds reach the original payment method in 5 to 7 business days.",
    "giftcard": "Orders paid with a gift card are refunded as store credit.",
    "shipping": "Standard shipping takes 3 to 5 days; express shipping arrives the next day.",
    "damaged":  "If an item arrives damaged, upload a photo and we will send a replacement.",
    "e1042":    "Error E1042 means the payment was declined by the bank; try another card.",
    "password": "To reset your password, click Forgot password on the sign-in page.",
    "cancel":   "You can cancel an order free of charge until it has been shipped.",
    "warranty": "Electronics carry a one-year warranty against manufacturing defects.",
    "e2210":    "Error E2210 means the delivery address could not be verified; check the postcode.",
    "e1043":    "Error E1043 means the card has expired; update the expiry date.",
    "e1044":    "Error E1044 means the CVV did not match; re-enter the security code.",
}
# Relevance labels for evaluation: query -> {doc_id: grade}; grade 2 = answers it, 1 = partly relevant
QRELS = {
    "how long until I get my money back": {"timeline": 2, "refund": 1},
    "what does E1042 mean":               {"e1042": 2},
    "my parcel came broken":              {"damaged": 2, "warranty": 1},
    "can I return an ebook":              {"digital": 2, "refund": 1},
    "E2210":                              {"e2210": 2},
    "error E1044 at checkout":            {"e1044": 2},
}
