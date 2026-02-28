# from google import genai

# client = genai.Client()

# result = client.models.embed_content(
#         model="gemini-embedding-001",
#         contents= [
#             "What is the meaning of life?",
#         ])

# for embedding in result.embeddings:
#     print(embedding)


from dotenv import load_dotenv, find_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

_ = load_dotenv(find_dotenv())

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)

# result = embeddings.embed_query("What is the meaning of life?")

text = ["'page_content='Headline: Soud potvrdil platnost pohledávek Citibank za OKD za 10 miliard korun. Rozhodnutí je nepravomocn Brief: Pohledávky za více než deset miliard korun, které za společností OKD přihlásila v roce 2016 britská banka Citibank, jsou oprávněné. Ve středu o tom opět rozhodl Insolvenční soud v Ostravě. Rozhodnutí ale zatím není pravomocné a je možné, že stejně jako po prvním rozsudku v roce 2019 přijde odvolání' metadata={'url': 'https://www.irozhlas.cz/ekonomika/citibank-okd-pohledavky-platne-insolvencni-soud_2109221437_tzr', 'headline': 'Soud potvrdil platnost pohledávek Citibank za OKD za 10 miliard korun. Rozhodnutí je nepravomocné', 'brief': 'Pohledávky za více než deset miliard korun, které za společností OKD přihlásila v roce 2016 britská banka Citibank, jsou oprávněné. Ve středu o tom opět rozhodl Insolvenční soud v Ostravě. Rozhodnutí ale zatím není pravomocné a je možné, že stejně jako po prvním rozsudku v roce 2019 přijde odvolání', 'authors': '[]', 'keywords': 'Okd' 'Citibank' 'Pohledávky' 'Ostrava' 'Soud' 'Pohledávka', 'category': 5, 'category_unclean': 'Ekonomika', 'date': '2021-09-22T00:00:00', 'comments_num': nan, 'server': 6, 'document_id': 0, 'start_index': 0}'"]
result = embeddings.embed_documents(text)

print(result[:50])