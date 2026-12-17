
import os
import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage

# Load API key securely from .env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

llm = ChatOpenAI(
    model="gpt-4o",
    api_key=api_key
)

cart = []


@tool
def get_products() -> str:
    """Display all available products."""

    response = requests.get(
        "https://fakestoreapi.com/products",
        timeout=15
    )
    response.raise_for_status()
    data = response.json()

    products = "Available Products:\n"

    for product in data:
        products += (
            f"ID: {product['id']}, "
            f"Name: {product['title']}, "
            f"Price: ${product['price']}\n"
        )

    return products


@tool
def add_to_cart(product_id: int) -> str:
    """Add a product to the cart using product ID."""

    response = requests.get(
        "https://fakestoreapi.com/products",
        timeout=15
    )
    response.raise_for_status()
    data = response.json()

    for product in data:
        if product["id"] == product_id:
            cart.append(product)

            return (
                f"{product['title']} added to cart. "
                f"Price: ${product['price']}"
            )

    return "Product not found."


@tool
def show_cart() -> str:
    """Display cart products and total price."""

    if len(cart) == 0:
        return "Your cart is empty."

    cart_details = "Your Cart:\n"
    total_price = 0

    for product in cart:
        cart_details += (
            f"{product['title']} - "
            f"${product['price']}\n"
        )

        total_price += product["price"]

    cart_details += f"Total Price: ${total_price:.2f}"

    return cart_details


# Bind Tools
llm_with_tools = llm.bind_tools([
    get_products,
    add_to_cart,
    show_cart
])


# Tool Map
tool_map = {
    "get_products": get_products,
    "add_to_cart": add_to_cart,
    "show_cart": show_cart
}


# Agent Loop
while True:

    prompt = input("Enter prompt (type exit to stop): ")

    if prompt.strip().lower() == "exit":
        break

    response = llm_with_tools.invoke(prompt)

    if response.tool_calls:

        messages = [
            HumanMessage(content=prompt),
            response
        ]

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            tool_output = tool_map[tool_name].invoke(
                tool_args
            )

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_output
            })

        final_msg = llm_with_tools.invoke(messages)

        print(final_msg.content)

    else:
        print(response.content)
