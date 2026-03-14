package com.example.backgroundre;

import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;

import androidx.activity.EdgeToEdge;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Collections;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

public class MainActivity extends AppCompatActivity {

    ImageView inputimage,outimage;
    Button selectbtn,removebtn;

    Bitmap bitmap;

    OrtEnvironment env;
    OrtSession session;

    int IMAGE_SIZE=512;



    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        setContentView(R.layout.activity_main);
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main), (v, insets) -> {
            Insets systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars());
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom);
            return insets;
        });

        inputimage=findViewById(R.id.inputImage);
        outimage=findViewById(R.id.outputImage);
        selectbtn=findViewById(R.id.selectBtn);
        removebtn=findViewById(R.id.removeBtn);

        loadModel();

        selectbtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                selectImage();

            }
        });

        removebtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if(bitmap!=null){
                    removeBackground(bitmap);

                }
            }
        });
    }


    private void selectImage(){
        Intent intent=new Intent(Intent.ACTION_PICK);
        intent.setType("image/*");
        startActivityForResult(intent,1);

    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if(requestCode==1 && data!=null){
            try{
                Uri uri=data.getData();
                bitmap=MediaStore.Images.Media.getBitmap(getContentResolver(),uri);
                inputimage.setImageBitmap(bitmap);




            }catch (Exception e){
                e.printStackTrace();
            }
        }
    }

    private void loadModel(){
        try{
            env=OrtEnvironment.getEnvironment();
            InputStream is=getAssets().open("modnet.onnx");
                    byte[] model=new byte[is.available()];
            is.read(model);
            session=env.createSession(model);

        }catch (Exception e){
            e.printStackTrace();
        }
    }

    private void removeBackground(Bitmap bitmap){
        try{

            Bitmap resized = Bitmap.createScaledBitmap(bitmap, IMAGE_SIZE, IMAGE_SIZE, true);

            float[] input = new float[1 * 3 * IMAGE_SIZE * IMAGE_SIZE];

            int pixel=0;

            for(int y=0;y<IMAGE_SIZE;y++){
                for(int x=0;x<IMAGE_SIZE;x++){

                    int px=resized.getPixel(x,y);

                    float r=((px>>16)&0xff)/255f;
                    float g=((px>>8)&0xff)/255f;
                    float b=(px&0xff)/255f;

                    input[pixel] = r;
                    input[pixel + IMAGE_SIZE*IMAGE_SIZE] = g;
                    input[pixel + 2*IMAGE_SIZE*IMAGE_SIZE] = b;

                    pixel++;
                }
            }

            OnnxTensor tensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(input),
                    new long[]{1,3,IMAGE_SIZE,IMAGE_SIZE}
            );

            OrtSession.Result result = session.run(
                    Collections.singletonMap("input", tensor)
            );

            float[][][][] mask = (float[][][][]) result.get(0).getValue();

            Bitmap output = Bitmap.createBitmap(IMAGE_SIZE,IMAGE_SIZE,Bitmap.Config.ARGB_8888);

            for(int y=0;y<IMAGE_SIZE;y++){
                for(int x=0;x<IMAGE_SIZE;x++){

                    float m = mask[0][0][y][x];

                    int pixelColor = resized.getPixel(x,y);

                    int alpha = (int)(m*255);

                    output.setPixel(x,y,(alpha<<24) | (pixelColor & 0x00ffffff));
                }
            }

            outimage.setImageBitmap(output);

        }catch(Exception e){
            e.printStackTrace();
        }

    }
    }
