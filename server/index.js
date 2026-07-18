const express = require("express");
const multer = require("multer");
const fs = require("fs");
const dotenv = require("dotenv");
const { GoogleGenAI } = require("@google/genai");
const { getDocument } = require("pdfjs-dist/legacy/build/pdf.mjs");
const { QdrantClient } = require("@qdrant/js-client-rest");

dotenv.config();

// or connect to Qdrant Cloud
const client = new QdrantClient({
    url: process.env.QDRANT_URL,
    apiKey: process.env.QDRANT_API_KEY,
});

const app = express();
app.use(express.json());

const upload = multer({
    dest: "uploads/"
});

const ai = new GoogleGenAI({
    apiKey: process.env.GOOGLE_API_KEY
});

// Extract text from PDF
async function extractPdfText(filePath) {
    const data = new Uint8Array(fs.readFileSync(filePath));

    const pdf = await getDocument({
        data,
        useSystemFonts: true,
    }).promise;

    let text = "";

    for (let pageNum = 1; pageNum <= pdf.numPages; pageNum++) {
        const page = await pdf.getPage(pageNum);

        const content = await page.getTextContent();

        const pageText = content.items
            .map(item => item.str)
            .join(" ");

        text += pageText + "\n";
    }

    return {
        text,
        pages: pdf.numPages,
    };
}
app.get("/create-collection", async (req, res) => {
  await client.createCollection("pdf-docs", {
    vectors: {
      size: 3072,
      distance: "Cosine",
    },
  });

  res.send("Collection created");
});

app.get("/", (req, res) => {
    res.send("Chat with PDF API Running");
});
async function createEmbedding(text) {
  const response = await ai.models.embedContent({
     model: "gemini-embedding-001", 
    contents: text,
  });
   
  return response.embeddings[0].values;
}
function cosineSimilarity(vecA, vecB) {
  let dotProduct = 0;

  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
  }

  return dotProduct;
}

app.post("/upload", upload.single("pdf"), async (req, res) => {

    try {

        if (!req.file) {
            return res.status(400).json({
                success: false,
                message: "Please upload a PDF."
            });
        }

         

        const pdfData = await extractPdfText(req.file.path);

        if (!pdfData.text.trim()) {
            return res.status(400).json({
                success: false,
                message: "No text found in PDF."
            });
        }
        const text=pdfData.text;
        const question = req.body.question || "What is HTTP?";
        const questionEmbedding = await createEmbedding(question);
 
       let  chunks=text.split("\n\n").filter(chunk => chunk.trim()!='');
        let embeddingsarray= [];
        for(const chunk of chunks){
            const embedding=await createEmbedding(chunk);
            embeddingsarray.push({text:chunk,embedding});
        }

        const points = embeddingsarray.map((item, index) => ({
  id: index + 1,
  vector: item.embedding,
  payload: {
    text: item.text,
  },
}));
await client.upsert("pdf-docs", {
  wait: true,
  points: points,
});


        // let bestchunk=null;
        // let bestscore=-Infinity;
        // for(const item of embeddingsarray){
        //     const score=cosineSimilarity(questionEmbedding,item.embedding);
        //     if(score > bestscore){
        //         bestscore=score;
        //         bestchunk=item.text;
        //     }
        // }
        const searchResult = await client.search("pdf-docs", {
  vector: questionEmbedding,
  limit: 1,
});
const bestChunk = searchResult[0].payload.text;

        

        const prompt = `
You are an AI assistant.

Answer ONLY from the following PDF context.

Context:
${bestChunk}

Question:
${question}

If the answer is not present in the context, reply:
"I couldn't find that information in the uploaded PDF."
`;

        const response = await ai.models.generateContent({
            model: "gemini-2.5-flash",
            contents: prompt
        });

        fs.unlinkSync(req.file.path);

        res.json({
            success: true,
            pages: pdfData.pages,
            question,
            answer: response.text,
            extractedCharacters: bestChunk
        });

    } catch (err) {

        console.error(err);

        if (req.file && fs.existsSync(req.file.path)) {
            fs.unlinkSync(req.file.path);
        }

        res.status(500).json({
            success: false,
            error: err.message,
            stack: err.stack
        });
    }

});

const PORT = process.env.PORT || 3000;

app.listen(PORT, () => {
    console.log(`Server running on port ${PORT}`);
});