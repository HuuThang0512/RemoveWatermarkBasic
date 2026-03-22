import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });

export async function removeWatermarkFromImage(
  base64Image: string, 
  mimeType: string, 
  selections: { x: number; y: number; width: number; height: number; imgWidth: number; imgHeight: number }[] = []
) {
  try {
    const normalizedSelections = selections.map(s => {
      const ymin = Math.round((s.y / s.imgHeight) * 1000);
      const xmin = Math.round((s.x / s.imgWidth) * 1000);
      const ymax = Math.round(((s.y + s.height) / s.imgHeight) * 1000);
      const xmax = Math.round(((s.x + s.width) / s.imgWidth) * 1000);
      return `[${ymin}, ${xmin}, ${ymax}, ${xmax}]`;
    });

    const prompt = selections.length > 0 
      ? `CRITICAL TASK: Completely ERASE and REMOVE all watermarks, logos, icons, and text located within these normalized regions (format [ymin, xmin, ymax, xmax] in 0-1000 scale): ${normalizedSelections.join(', ')}. 
         INSTRUCTIONS:
         1. Identify the exact pixels of the watermark/logo inside the boxes.
         2. Replace those pixels by seamlessly inpainting the background using surrounding context.
         3. Ensure NO ghosting, NO outlines, and NO traces of the original logo remain.
         4. The result must look like the logo was NEVER there.
         Return ONLY the final edited image with NO text explanation.`
      : `Identify and REMOVE all watermarks, logos, and text overlays from this image. Fill the areas naturally with the surrounding background. Return ONLY the edited image.`;

    // Try gemini-2.0-flash-exp first (has free tier), fallback to gemini-2.5-flash-image
    const models = ['gemini-2.0-flash-exp', 'gemini-2.5-flash-image'];
    
    for (const model of models) {
      try {
        const config: any = { responseModalities: ['IMAGE', 'TEXT'] };
        const response = await ai.models.generateContent({
          model,
          contents: {
            parts: [
              {
                inlineData: {
                  data: base64Image.split(',')[1],
                  mimeType: mimeType as any,
                },
              },
              { text: prompt },
            ],
          },
          config,
        });

        for (const part of response.candidates?.[0]?.content?.parts || []) {
          if (part.inlineData) {
            return `data:${part.inlineData.mimeType};base64,${part.inlineData.data}`;
          }
        }
      } catch (modelErr: any) {
        const isQuota = modelErr?.message?.includes('429') || modelErr?.status === 429 ||
                        modelErr?.message?.includes('RESOURCE_EXHAUSTED');
        const isNotFound = modelErr?.message?.includes('404') || modelErr?.message?.includes('not found');
        // Try next model only on 404 (model not available); on quota error, re-throw immediately
        if (isQuota) throw modelErr;
        if (!isNotFound && model === models[models.length - 1]) throw modelErr;
      }
    }
    throw new Error("No image returned from AI — model may not support image output");
  } catch (error: any) {
    // Reformat quota errors into user-friendly messages
    const msg = error?.message || String(error);
    if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429') || msg.includes('quota')) {
      throw new Error(
        'Gemini API quota đã hết (HTTP 429). Vui lòng:\n' +
        '• Dùng chế độ "Content Fill" hoặc "Smart Blur" (không cần API)\n' +
        '• Hoặc đợi quota reset (thường sau 1 phút hoặc qua ngày hôm sau)\n' +
        '• Hoặc nâng cấp lên Gemini paid plan tại ai.google.dev'
      );
    }
    throw error;
  }
}
